<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { api } from '../api'
import { followTrace, singleFlight } from '../traceStream'
import { findCall } from '../turnRows'
import { t } from '../i18n'
import { FINAL, fmtContext, fmtDuration, fmtSpeed, fmtTime, groupModelEvents, hasDiff, modelSwitchSummary, prettyArgs, taskDuration } from '../util'
import { taskImages } from '../images'
import DiffModal from '../components/DiffModal.vue'
import ImageThumb from '../components/ImageThumb.vue'
import MarkdownView from '../components/MarkdownView.vue'
import StatusBadge from '../components/StatusBadge.vue'
import ToolBrief from '../components/ToolBrief.vue'

// -- the diff modal of an edit tool call ----------------------------------------
// Held by the tool call's id and looked up in the current rows (DiffModal.vue).
const diffId = ref('')      // the edit/write tool call whose diff is shown in the modal
function openDiff(call) {
  diffId.value = call.id
}
function closeDiff() {
  diffId.value = ''
}
const diffCall = computed(() => diffId.value ? findCall(rows.value, diffId.value) : null)

const props = defineProps({ id: String })
const task = ref(null)
const events = ref([])
const error = ref('')
const now = ref(Date.now())

async function loadTask() {
  try {
    task.value = await api.get('/tasks/' + props.id)
  } catch (e) {
    error.value = e.message
  }
}

// Counters and status live on the task row: not read while the stored trace is
// replayed, once when it has arrived (or a reconnect has caught up), and live
// at most one read in flight plus one after a burst (ADR 0048).
const refreshTask = singleFlight(loadTask)
// The stream has been down for a few seconds (ADR 0048).
const streamDown = ref(false)

let trace, tick
onMounted(async () => {
  await loadTask()
  if (!task.value) return
  let caughtUp = false
  // traceStream.js resumes from the last stored event after a drop and drops
  // what was seen; the task stream is not paged (ADR 0048).
  trace = followTrace({
    path: `/tasks/${props.id}/stream`,
    limit: null,
    onEvent: (ev) => {
      if (ev.type === 'delta' || ev.type === 'activity') return // streamed text is only shown in chat
      events.value.push(ev)
      if (ev.type !== 'tool_result' && caughtUp) refreshTask()
    },
    onCaughtUp: () => {
      caughtUp = true
      refreshTask()
    },
    onDown: (down) => (streamDown.value = down),
  })
  tick = setInterval(() => (now.value = Date.now()), 1000)
})
onUnmounted(() => {
  trace?.stop()
  clearInterval(tick)
})

const live = computed(() => task.value && !FINAL.includes(task.value.status))
// A result is the answer of a succeeded task, the conclusion of one over its
// limit, or else a conclusion generated for it afterwards (ADR 0103).
const resultTitle = computed(() => {
  const s = task.value?.status
  return t(s === 'succeeded' ? 'detail.result' : s === 'over_limit' ? 'detail.overLimitResult' : 'detail.generatedResult')
})

// Fold the flat event list into rows: each model call carries its tool calls,
// and each tool call is paired with the result that arrived for it.
const rows = computed(() => {
  const out = []
  const pending = new Map()
  let round = 0
  for (const ev of events.value) {
    if (ev.type === 'llm_call') {
      round += 1
      const calls = ev.data.tool_calls.map((c) => ({ ...c, result: null, hasDiff: hasDiff(c) }))
      for (const c of calls) pending.set(c.id, c)
      out.push({ ...ev, round, calls })
    } else if (ev.type === 'tool_result') {
      const call = pending.get(ev.data.id)
      if (call) {
        call.result = ev.data
        pending.delete(ev.data.id)
      }
    } else if (ev.type !== 'status' || ev.data.status !== 'queued') {
      out.push(ev)
    }
  }
  return out
})

async function cancel() {
  await api.post(`/tasks/${props.id}/cancel`)
  loadTask()
}
</script>

<template>
  <p><a href="#/tasks">← {{ t('common.back') }}</a></p>
  <p v-if="error" class="error-text">{{ error }}</p>
  <template v-if="task">
    <div class="card">
      <div class="row" style="margin-bottom: 12px">
        <StatusBadge :status="task.status" />
        <span class="mono">{{ task.id }}</span>
        <span v-if="task.queue_position" class="muted small">{{ t('detail.queuePosition', { n: task.queue_position }) }}</span>
        <span class="spacer"></span>
        <button v-if="live" class="danger" @click="cancel">{{ t('detail.cancelTask') }}</button>
      </div>
      <div class="table-wrap">
        <table class="facts">
          <thead>
            <tr>
              <th>{{ t('tasks.created') }}</th>
              <th>{{ t('tasks.caller') }}</th>
              <th>{{ t('tasks.model') }}</th>
              <th>{{ t('tasks.duration') }}</th>
              <th>{{ t('detail.timeout') }}</th>
              <th>{{ t('detail.rounds') }}</th>
              <th>{{ t('detail.toolCalls') }}</th>
              <th>{{ t('detail.tokens') }}</th>
              <th>{{ t('detail.speed') }}</th>
              <th>{{ t('detail.context') }}</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td class="nowrap">{{ fmtTime(task.created_at) }}</td>
              <td>{{ task.caller || '—' }}</td>
              <td>{{ task.models.join(' → ') || '—' }}</td>
              <td class="nowrap">{{ taskDuration(task, now) || '—' }}</td>
              <td class="nowrap">{{ task.timeout_s ? fmtDuration(task.timeout_s) : t('tasks.defaultLimit') }}</td>
              <td>{{ task.rounds }}</td>
              <td>{{ task.tool_calls }}</td>
              <td class="nowrap">{{ task.prompt_tokens.toLocaleString() }} / {{ task.completion_tokens.toLocaleString() }}</td>
              <td class="nowrap">{{ fmtSpeed(task.completion_tokens, task.gen_ms) || '—' }}</td>
              <td class="nowrap">{{ fmtContext(task.context_tokens, task.context_window) || '—' }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="small" style="margin-top: 10px"><span class="muted">{{ t('detail.cwd') }}</span> <span class="mono">{{ task.cwd }}</span></div>
    </div>

    <div class="card">
      <h3>{{ t('detail.instruction') }}</h3>
      <div v-if="taskImages(task).length" class="thumbs">
        <ImageThumb v-for="(im, i) in taskImages(task)" :key="i + im.id" v-bind="im" />
      </div>
      <MarkdownView :text="task.instruction" />
    </div>

    <!-- why it failed or went over its limit first, then the conclusion written from it -->
    <div v-if="task.error" class="card">
      <h3>{{ t('detail.error') }}</h3>
      <div class="markdown error-text">{{ task.error }}</div>
    </div>
    <div v-if="task.result" class="card">
      <h3>{{ resultTitle }}</h3>
      <MarkdownView :text="task.result" />
    </div>

    <div class="card">
      <div class="row" style="margin-bottom: 12px">
        <h3 style="margin: 0">{{ t('detail.trace') }}</h3>
        <span v-if="live" class="badge running">{{ t('detail.live') }}</span>
        <span v-if="streamDown" class="conn-down">⚠ {{ t('common.reconnecting') }}</span>
      </div>
      <div class="trace">
        <template v-for="ev in groupModelEvents(rows)" :key="ev.id">
          <template v-if="ev.type === 'model_switch'">
            <details v-if="ev.events.length > 1" class="ev warn model-switch">
              <span class="when">{{ fmtTime(ev.events[0].ts) }}</span>
              <summary>{{ modelSwitchSummary(ev.events) }}</summary>
              <div v-for="e in ev.events" :key="e.id" class="switch-step">
                <span class="when">{{ fmtTime(e.ts) }}</span>
                <template v-if="e.type === 'model_selected'">{{ t('detail.modelSelected', e.data) }}</template>
                <template v-else-if="e.type === 'model_unavailable'">
                  {{ t('detail.modelUnavailable', { model: e.data.model, reason: t('detail.unavail_' + e.data.reason) }) }}
                  <template v-if="e.data.cooldown_until">（{{ t('detail.cooldownUntil', { time: fmtTime(e.data.cooldown_until) }) }}）</template>
                </template>
                <template v-else-if="e.type === 'model_failed'">{{ t('detail.modelFailed', e.data) }}<template v-if="e.data.cooldown_until">（{{ t('detail.cooldownUntil', { time: fmtTime(e.data.cooldown_until) }) }}）</template><pre>{{ e.data.error }}</pre></template>
                <template v-else-if="e.type === 'failover'">{{ t('detail.failover', e.data) }}</template>
                <template v-else-if="e.type === 'retry'">{{ t('detail.retry', e.data) }}</template>
                <template v-else-if="e.type === 'model_busy'">{{ t('detail.modelBusy', e.data) }}</template>
                <template v-else-if="e.type === 'model_wait'">{{ t('detail.modelWait', e.data) }}</template>
                <template v-else-if="e.type === 'escalation'">{{ t('detail.escalation', { from: e.data.from, to: e.data.to, tokens: e.data.context_tokens.toLocaleString(), fromWindow: e.data.from_window.toLocaleString(), toWindow: e.data.to_window.toLocaleString() }) }}</template>
              </div>
            </details>
            <div v-else :class="['ev', { info: ev.events[0].type === 'model_selected', bad: ev.events[0].type === 'model_failed', warn: !['model_selected', 'model_failed'].includes(ev.events[0].type) }]">
              <span class="when">{{ fmtTime(ev.events[0].ts) }}</span>
              <template v-if="ev.events[0].type === 'model_selected'">{{ t('detail.modelSelected', ev.events[0].data) }}</template>
              <template v-else-if="ev.events[0].type === 'model_unavailable'">
                {{ t('detail.modelUnavailable', { model: ev.events[0].data.model, reason: t('detail.unavail_' + ev.events[0].data.reason) }) }}
                <template v-if="ev.events[0].data.cooldown_until">（{{ t('detail.cooldownUntil', { time: fmtTime(ev.events[0].data.cooldown_until) }) }}）</template>
              </template>
              <template v-else-if="ev.events[0].type === 'model_failed'">{{ t('detail.modelFailed', ev.events[0].data) }}<template v-if="ev.events[0].data.cooldown_until">（{{ t('detail.cooldownUntil', { time: fmtTime(ev.events[0].data.cooldown_until) }) }}）</template><pre>{{ ev.events[0].data.error }}</pre></template>
              <template v-else-if="ev.events[0].type === 'failover'">{{ t('detail.failover', ev.events[0].data) }}</template>
              <template v-else-if="ev.events[0].type === 'retry'">{{ t('detail.retry', ev.events[0].data) }}</template>
              <template v-else-if="ev.events[0].type === 'model_busy'">{{ t('detail.modelBusy', ev.events[0].data) }}</template>
              <template v-else-if="ev.events[0].type === 'model_wait'">{{ t('detail.modelWait', ev.events[0].data) }}</template>
              <template v-else-if="ev.events[0].type === 'escalation'">{{ t('detail.escalation', { from: ev.events[0].data.from, to: ev.events[0].data.to, tokens: ev.events[0].data.context_tokens.toLocaleString(), fromWindow: ev.events[0].data.from_window.toLocaleString(), toWindow: ev.events[0].data.to_window.toLocaleString() }) }}</template>
            </div>
          </template>

          <div v-else-if="ev.type === 'status'" class="ev" :class="{ bad: ev.data.status === 'failed', warn: ['over_limit', 'timeout'].includes(ev.data.status) }">
            <span class="when">{{ fmtTime(ev.ts) }}</span>
            <StatusBadge :status="ev.data.status" :still="task.status !== 'running'" />
            <div v-if="ev.data.error" class="markdown error-text small">{{ ev.data.error }}</div>
          </div>

          <div v-else-if="ev.type === 'step_limit'" class="ev warn">
            <span class="when">{{ fmtTime(ev.ts) }}</span>{{ t('detail.stepLimit', ev.data) }}
          </div>

          <div v-else-if="ev.type === 'over_limit'" class="ev warn">
            <span class="when">{{ fmtTime(ev.ts) }}</span>{{ t(ev.data.kind === 'steps' ? 'detail.overLimitSteps' : 'detail.overLimitTime', ev.data) }}
          </div>

          <div v-else-if="ev.type === 'loop_warning'" class="ev warn">
            <span class="when">{{ fmtTime(ev.ts) }}</span>
            🔁 {{ t(ev.data.kind === 'exact_repeat' ? 'detail.loopWarningRepeat' : 'detail.loopWarningError', ev.data) }}
          </div>

          <div v-else-if="ev.type === 'soft_trim'" class="ev">
            <span class="when">{{ fmtTime(ev.ts) }}</span>
            ✂️ {{ t('detail.softTrim', { count: ev.data.trimmed_count, before: ev.data.before_tokens.toLocaleString(), after: ev.data.after_tokens.toLocaleString() }) }}
          </div>

          <div v-else-if="ev.type === 'compaction'" class="ev warn">
            <span class="when">{{ fmtTime(ev.ts) }}</span>
            {{ t('detail.compaction', { model: ev.data.model, before: ev.data.before_tokens.toLocaleString(), after: ev.data.after_tokens.toLocaleString() }) }}
            <span v-if="ev.data.cache_reused" class="badge available" style="margin-left: 6px">{{ t('detail.compactionCacheReused') }}</span>
            <details class="fold">
              <summary>{{ t('detail.summary') }}</summary>
              <pre>{{ ev.data.summary }}</pre>
            </details>
          </div>

          <div v-else-if="ev.type === 'llm_call'" class="ev llm">
            <div>
              <span class="when">{{ fmtTime(ev.ts) }}</span>
              <strong>{{ t('detail.round', { n: ev.round }) }}</strong>
              <span class="note stats">
                <span class="stat">🤖 <span class="mono">{{ ev.data.model }}</span></span>
                <span v-if="ev.data.effort" class="stat">🧠 <span class="mono">{{ ev.data.effort }}</span></span>
                <span class="stat">⏱ {{ fmtDuration(ev.data.duration_ms / 1000) }}</span>
                <template v-if="ev.data.usage?.prompt_tokens">
                  <span class="stat">📥 {{ t('detail.tokIn') }} {{ ev.data.usage.prompt_tokens.toLocaleString() }} / 📤 {{ t('detail.tokOut') }} {{ (ev.data.usage.completion_tokens || 0).toLocaleString() }} tok</span>
                </template>
                <span v-if="ev.data.tokens_per_s" class="stat">⚡ {{ fmtSpeed(ev.data.out_tokens, ev.data.gen_ms, ev.data.speed_estimated) }}</span>
                <span v-if="ev.data.ttft_ms != null" class="stat">🚀 {{ t('detail.firstToken') }} {{ fmtDuration(ev.data.ttft_ms / 1000) }}</span>
                <span v-if="ev.data.context_window" class="stat">🧮 {{ t('detail.context') }} {{ fmtContext(ev.data.context_tokens, ev.data.context_window) }}</span>
              </span>
            </div>
            <details v-if="ev.data.reasoning" class="fold">
              <summary>{{ t('detail.reasoning') }}</summary>
              <pre>{{ ev.data.reasoning }}</pre>
            </details>
            <div v-if="ev.data.content?.trim()" style="margin-top: 4px"><MarkdownView :text="ev.data.content" /></div>
            <template v-for="call in ev.calls" :key="call.id">
            <details class="tool" :class="{ bad: call.result?.is_error }">
              <summary>
                <span class="name mono">{{ call.name }}</span>
                <ToolBrief :args="call.arguments" />
                <span v-if="!call.result" class="badge running">{{ live ? t('detail.running') : '—' }}</span>
                <button v-if="call.hasDiff && call.name === 'edit' && !call.result?.is_error" type="button" class="diff-btn" :title="t('detail.diffPreview')" @click.stop.prevent="openDiff(call)">diff</button>
                <button v-else-if="call.hasDiff && call.name === 'write' && !call.result?.is_error" type="button" class="add-btn" :title="t('detail.addPreview')" @click.stop.prevent="openDiff(call)">add</button>
                <template v-if="call.result">
                  <span v-if="call.result.is_error" class="badge failed">{{ t('detail.error_tag') }}</span>
                  <span class="muted small">{{ fmtDuration(call.result.duration_ms / 1000) }}</span>
                </template>
              </summary>
              <div class="body">
                <pre>{{ prettyArgs(call.arguments) }}</pre>
                <pre v-if="call.result">{{ call.result.output }}</pre>
              </div>
            </details>
            <div v-if="call.result?.images?.length" class="thumbs tool-thumbs">
              <ImageThumb v-for="(im, i) in call.result.images" :key="i + im.id" :id="im.id" :width="im.width || 0" :height="im.height || 0" :size="64" />
            </div>
            </template>
          </div>
        </template>
      </div>
    </div>

    <DiffModal :call="diffCall" @close="closeDiff" />
  </template>
</template>
