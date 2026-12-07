<script setup>
// One turn of a conversation: the message, its trace and its footer (ADR 0048).
// The chat hands each turn in as an object it reuses while the turn's events and
// task row stay the same, so an unchanged turn is skipped when the chat re-renders.
// What changes by the second or by the token lives in small children: LiveTail
// (the streamed reply and thinking line), RunClock, RelTime.
import { computed, reactive } from 'vue'
import { t } from '../i18n'
import { fmtContext, fmtDuration, fmtSpeed, groupModelEvents, modelSwitchSummary, prettyArgs, taskDuration, turnText } from '../util'
import { taskImages } from '../images'
import { onReplyMenu } from '../copyMenu'
import ImageThumb from './ImageThumb.vue'
import LiveTail from './LiveTail.vue'
import MarkdownView from './MarkdownView.vue'
import RelTime from './RelTime.vue'
import StatusBadge from './StatusBadge.vue'
import ToolBrief from './ToolBrief.vue'

const props = defineProps({
  turn: Object, // { task, rows, running }
  live: Object, // the chat's streamed-text store, passed through to LiveTail
})
const emit = defineEmits(['diff'])

const groups = computed(() => groupModelEvents(props.turn.rows))
// The images the message carries (ADR 0053), in the order they were added.
const images = computed(() => taskImages(props.turn.task))

// A tool call's arguments and output are rendered when its fold is first
// opened and kept after that (ADR 0048): most are never opened, and a long
// session carries megabytes of them. Browser find-in-page cannot reach a fold
// that was never opened.
const opened = reactive(new Set())
function onToggle(id, e) {
  if (e.target.open) opened.add(id)
}

// A finished turn's duration needs no clock.
const doneDuration = (task) => taskDuration(task, (task.finished_at || 0) * 1000)
</script>

<template>
  <div class="turn" :data-task="turn.task.id">
    <div class="bubble user">
      <div v-if="images.length" class="thumbs">
        <ImageThumb v-for="(im, i) in images" :key="i + im.id" v-bind="im" />
      </div>
      <MarkdownView :text="turnText(turn.task)" />
    </div>
    <div class="trace">
      <template v-for="ev in groups" :key="ev.id">
        <template v-if="ev.type === 'model_switch'">
          <details v-if="ev.events.length > 1" class="note warn model-switch">
            <summary>{{ modelSwitchSummary(ev.events) }}</summary>
            <div v-for="e in ev.events" :key="e.id" class="switch-step">
              <template v-if="e.type === 'model_selected'">{{ t('detail.modelSelected', e.data) }}</template>
              <template v-else-if="e.type === 'model_unavailable'">
                {{ t('detail.modelUnavailable', { model: e.data.model, reason: t('detail.unavail_' + e.data.reason) }) }}
                <template v-if="e.data.cooldown_until">（<RelTime :ts="e.data.cooldown_until" label="detail.cooldownUntil" />）</template>
              </template>
              <template v-else-if="e.type === 'model_failed'">{{ t('detail.modelFailed', e.data) }}<template v-if="e.data.cooldown_until">（<RelTime :ts="e.data.cooldown_until" label="detail.cooldownUntil" />）</template><pre>{{ e.data.error }}</pre></template>
              <template v-else-if="e.type === 'failover'">{{ t('detail.failover', e.data) }}</template>
              <template v-else-if="e.type === 'retry'">{{ t('detail.retry', e.data) }}</template>
              <template v-else-if="e.type === 'model_busy'">{{ t('detail.modelBusy', e.data) }}</template>
              <template v-else-if="e.type === 'model_wait'">{{ t('detail.modelWait', e.data) }}</template>
              <template v-else-if="e.type === 'escalation'">{{ t('detail.escalation', { from: e.data.from, to: e.data.to, tokens: e.data.context_tokens.toLocaleString(), fromWindow: e.data.from_window.toLocaleString(), toWindow: e.data.to_window.toLocaleString() }) }}</template>
            </div>
          </details>
          <div v-else class="note warn">
            <template v-if="ev.events[0].type === 'model_selected'">{{ t('detail.modelSelected', ev.events[0].data) }}</template>
            <template v-else-if="ev.events[0].type === 'model_unavailable'">
              {{ t('detail.modelUnavailable', { model: ev.events[0].data.model, reason: t('detail.unavail_' + ev.events[0].data.reason) }) }}
              <template v-if="ev.events[0].data.cooldown_until">（<RelTime :ts="ev.events[0].data.cooldown_until" label="detail.cooldownUntil" />）</template>
            </template>
            <template v-else-if="ev.events[0].type === 'model_failed'">{{ t('detail.modelFailed', ev.events[0].data) }}<template v-if="ev.events[0].data.cooldown_until">（<RelTime :ts="ev.events[0].data.cooldown_until" label="detail.cooldownUntil" />）</template><pre>{{ ev.events[0].data.error }}</pre></template>
            <template v-else-if="ev.events[0].type === 'failover'">{{ t('detail.failover', ev.events[0].data) }}</template>
            <template v-else-if="ev.events[0].type === 'retry'">{{ t('detail.retry', ev.events[0].data) }}</template>
            <template v-else-if="ev.events[0].type === 'model_busy'">{{ t('detail.modelBusy', ev.events[0].data) }}</template>
            <template v-else-if="ev.events[0].type === 'model_wait'">{{ t('detail.modelWait', ev.events[0].data) }}</template>
            <template v-else-if="ev.events[0].type === 'escalation'">{{ t('detail.escalation', { from: ev.events[0].data.from, to: ev.events[0].data.to, tokens: ev.events[0].data.context_tokens.toLocaleString(), fromWindow: ev.events[0].data.from_window.toLocaleString(), toWindow: ev.events[0].data.to_window.toLocaleString() }) }}</template>
          </div>
        </template>
        <div v-else-if="ev.type === 'step_limit'" class="note warn">{{ t('detail.stepLimit', ev.data) }}</div>
        <div v-else-if="ev.type === 'over_limit'" class="note warn">{{ t(ev.data.kind === 'steps' ? 'detail.overLimitSteps' : 'detail.overLimitTime', ev.data) }}</div>
        <div v-else-if="ev.type === 'skills_attached'" class="note" :title="ev.data.skills.map((x) => x.path).join('\n')">
          🧩 {{ t('detail.skillsAttached', { names: ev.data.skills.map((x) => '/' + x.name).join(' ') }) }}
        </div>
        <div v-else-if="ev.type === 'loop_warning'" class="note warn">
          🔁 {{ t(ev.data.kind === 'exact_repeat' ? 'detail.loopWarningRepeat' : 'detail.loopWarningError', ev.data) }}
        </div>
        <div v-else-if="ev.type === 'soft_trim'" class="note">
          ✂️ {{ t('detail.softTrim', { count: ev.data.trimmed_count, before: ev.data.before_tokens.toLocaleString(), after: ev.data.after_tokens.toLocaleString() }) }}
        </div>
        <div v-else-if="ev.type === 'compaction'" class="note warn compaction">
          {{ t('detail.compaction', { model: ev.data.model, before: ev.data.before_tokens.toLocaleString(), after: ev.data.after_tokens.toLocaleString() }) }}
          <span v-if="ev.data.cache_reused" class="badge available" style="margin-left: 6px">{{ t('detail.compactionCacheReused') }}</span>
          <details class="fold">
            <summary>{{ t('detail.summary') }}</summary>
            <pre>{{ ev.data.summary }}</pre>
          </details>
        </div>
        <div v-else-if="ev.type === 'llm_call'" class="round">
          <details v-if="ev.data.reasoning" class="fold">
            <summary>{{ t('detail.reasoning') }}</summary>
            <pre>{{ ev.data.reasoning }}</pre>
          </details>
          <!-- Some models put only newlines before a tool call: no words, no bubble (as the TUI does). -->
          <div v-if="ev.data.content?.trim()" class="bubble assistant" @contextmenu="onReplyMenu($event, () => ev.data.content)"><MarkdownView :text="ev.data.content" /></div>
          <template v-for="call in ev.calls" :key="call.id">
          <details class="tool" :class="{ bad: call.result?.is_error }" @toggle="onToggle(call.id, $event)">
            <summary>
              <span class="name mono">{{ call.name }}</span>
              <ToolBrief :args="call.arguments" />
              <span v-if="!call.result" class="badge running">{{ turn.running ? t('detail.running') : '—' }}</span>
              <button v-if="call.hasDiff && call.name === 'edit' && !call.result?.is_error" type="button" class="diff-btn" :title="t('detail.diffPreview')" @click.stop.prevent="emit('diff', call)">diff</button>
              <button v-else-if="call.hasDiff && call.name === 'write' && !call.result?.is_error" type="button" class="add-btn" :title="t('detail.addPreview')" @click.stop.prevent="emit('diff', call)">add</button>
              <template v-if="call.result">
                <span v-if="call.result.is_error" class="badge failed">{{ t('detail.error_tag') }}</span>
                <span class="muted small">{{ fmtDuration(call.result.duration_ms / 1000) }}</span>
              </template>
            </summary>
            <!-- rendered on first opening, kept after (ADR 0048) -->
            <div v-if="opened.has(call.id)" class="body">
              <pre>{{ prettyArgs(call.arguments) }}</pre>
              <pre v-if="call.result">{{ call.result.output }}</pre>
            </div>
          </details>
          <!-- images the tool returned, or the one view_image put back (ADR 0053):
               shown under the tool whether or not its fold is open -->
          <div v-if="call.result?.images?.length" class="thumbs tool-thumbs">
            <ImageThumb v-for="(im, i) in call.result.images" :key="i + im.id" :id="im.id" :width="im.width || 0" :height="im.height || 0" :size="64" />
          </div>
          </template>
          <div class="note stats">
            <span class="stat">🤖 <span class="mono">{{ ev.data.model }}</span></span>
            <span v-if="ev.data.effort" class="stat">🧠 <span class="mono">{{ ev.data.effort }}</span></span>
            <span class="stat">⏱ {{ fmtDuration(ev.data.duration_ms / 1000) }}</span>
            <template v-if="ev.data.usage?.prompt_tokens">
              <span class="stat">📥 {{ t('detail.tokIn') }} {{ ev.data.usage.prompt_tokens.toLocaleString() }} / 📤 {{ t('detail.tokOut') }} {{ (ev.data.usage.completion_tokens || 0).toLocaleString() }} tok</span>
            </template>
            <span v-if="ev.data.tokens_per_s" class="stat">⚡ {{ fmtSpeed(ev.data.out_tokens, ev.data.gen_ms, ev.data.speed_estimated) }}</span>
            <span v-if="ev.data.ttft_ms != null" class="stat">🚀 {{ t('detail.firstToken') }} {{ fmtDuration(ev.data.ttft_ms / 1000) }}</span>
          </div>
        </div>
      </template>
      <LiveTail :live="live" :task="turn.task" :running="turn.running" />
    </div>
    <div v-if="!turn.running" class="turn-foot" :class="{ bad: turn.task.status === 'failed' || (['over_limit', 'timeout'].includes(turn.task.status) && !turn.task.result) }">
      <StatusBadge v-if="turn.task.status !== 'succeeded'" :status="turn.task.status" />
      <span class="stat">🕐 <RelTime :ts="turn.task.finished_at" /></span>
      <span class="stat">⏱ {{ doneDuration(turn.task) }}</span>
      <span class="stat">🔁 {{ t('detail.rounds') }} {{ turn.task.rounds }}</span>
      <span class="stat">🔧 {{ t('detail.toolCalls') }} {{ turn.task.tool_calls }}</span>
      <span v-if="turn.task.context_window" class="stat">🧮 {{ t('detail.context') }} {{ fmtContext(turn.task.context_tokens, turn.task.context_window) }}</span>
      <span class="stat mono">🆔 {{ turn.task.id }}</span>
      <div v-if="turn.task.error" class="markdown error-text" style="flex-basis: 100%">{{ turn.task.error }}</div>
    </div>
  </div>
</template>
