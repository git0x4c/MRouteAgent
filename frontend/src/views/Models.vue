<script setup>
import { computed, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { api } from '../api'
import { t } from '../i18n'
import { fmtTime } from '../util'
import { askConfirm } from '../confirm'
import ModelImport from '../components/ModelImport.vue'

const providers = ref([])
const models = ref([])
const error = ref('')
const tests = reactive({}) // model id -> { busy, text, ok }
const providerForm = ref(null)
const modelForm = ref(null)
const showImport = ref(false) // 是否打开「导入模型」弹窗（ADR 0072）

// Thinking-strength request fields and the levels each accepts; values are
// stored and sent as strings, typed by the server (true/false -> bool, digits -> int).
const EFFORT_PARAMS = {
  reasoning_effort: ['minimal', 'low', 'medium', 'high'],
  reasoning: ['low', 'medium', 'high'],
  enable_thinking: ['true', 'false'],
  reasoning_budget: ['0', '1024', '8192', '16384', '32768'],
}
function effortLabel(v) {
  if (v === 'true') return t('models.effortTrue')
  if (v === 'false') return t('models.effortFalse')
  return v
}
function onEffortParamChange() {
  const allowed = EFFORT_PARAMS[modelForm.value.effort_param] || []
  if (!allowed.includes(modelForm.value.effort_value)) modelForm.value.effort_value = ''
}

// The model IDs the chosen provider offers; fetched from the provider itself
// so the Model ID field can be filled from a list instead of typed by hand.
const avail = reactive({ open: false, busy: false, error: '', items: [], filter: '', loadedFor: 0 })
const availFiltered = computed(() => {
  const f = avail.filter.trim().toLowerCase()
  return f ? avail.items.filter((id) => id.toLowerCase().includes(f)) : avail.items
})
async function loadAvailable() {
  // Only runs on an explicit click: the provider may be slow or unreachable,
  // so nothing is fetched merely from opening the dialog or changing provider.
  const f = modelForm.value
  if (!f?.provider_id) return
  if (avail.loadedFor === f.provider_id && avail.items.length) {
    avail.open = true
    return
  }
  avail.open = true
  avail.busy = true
  try {
    const r = await api.get(`/providers/${f.provider_id}/models`)
    avail.items = r.models
    avail.error = ''
    avail.loadedFor = f.provider_id
  } catch (e) {
    avail.error = e.message
  } finally {
    avail.busy = false
  }
}
function onProviderChange() {
  // The new provider offers different models: drop the cached list. It is
  // fetched on the next click of the list button, not automatically.
  avail.open = false
  avail.items = []
  avail.error = ''
  avail.filter = ''
  avail.loadedFor = 0
}
function pickAvailable(id) {
  modelForm.value.model = id
  avail.open = false
}

// The currency prices are shown and typed in (System settings, ADR 0105).
const currency = ref('CNY')
const unit = computed(() => t(currency.value === 'USD' ? 'models.unitUSD' : 'models.unitCNY'))
// A provider named Magpie bills its calls itself: no price is set here.
const isMagpie = (name) => (name || '').trim().toLowerCase().startsWith('magpie')
const formMagpie = computed(() => isMagpie(providers.value.find((p) => p.id === modelForm.value?.provider_id)?.name))

// Read once when the page opens: the list below refreshes every 10 seconds,
// and the whole settings object is not worth fetching that often.
async function loadCurrency() {
  try { currency.value = (await api.get('/settings')).currency || 'CNY' } catch {}
}

async function load() {
  try {
    ;[providers.value, models.value] = await Promise.all([api.get('/providers'), api.get('/models')])
    error.value = ''
  } catch (e) {
    error.value = e.message
  }
}
let timer
onMounted(() => {
  loadCurrency()
  load()
    timer = setInterval(load, 10000) // cooldowns start and end on their own
})
onUnmounted(() => clearInterval(timer))

// Rank of each distinct tier, so the table can say "tier 1, tier 2".
const tiers = computed(() => {
  const sorted = [...new Set(models.value.map((m) => m.tier))].sort((a, b) => a - b)
  return Object.fromEntries(sorted.map((t, i) => [t, i + 1]))
})

const SORT_COLS = [
  { key: 'tier', label: 'models.tier' },
  { key: 'model', label: 'models.modelId' },
  { key: 'provider', label: 'models.provider' },
  { key: 'context_window', label: 'models.contextWindow' },
  { key: 'concurrency', label: 'models.concurrency' },
  { key: 'effort', label: 'models.effort' },
  { key: 'state', label: 'models.state' },
]

// Display-only sorting of the models table. It starts pinned to the tier
// column, small numbers first — the backend's /models order follows the
// system's model_sort_chat instead, so the table here is ordered on its own.
// Clicking a header sorts by that column; clicking it again flips direction.
const sortKey = ref('tier')
const sortDir = ref('asc')
function setSort(key) {
  if (sortKey.value === key) sortDir.value = sortDir.value === 'asc' ? 'desc' : 'asc'
  else {
    sortKey.value = key
    sortDir.value = 'asc'
  }
}
function sortValue(m, key) {
  switch (key) {
    case 'tier': return m.tier
    case 'model': return (m.model || '').toLowerCase()
    case 'provider': return (m.provider_name || '').toLowerCase()
    case 'context_window': return m.context_window
    case 'concurrency': return m.concurrency
    case 'effort': return m.effort_param ? `${m.effort_param}=${m.effort_value}` : ''
    // Disabled first, then cooling down, then available.
    case 'state': return !m.enabled || !m.provider_enabled ? 0 : m.cooldown_until ? 1 : 2
    default: return 0
  }
}
const sortedModels = computed(() => {
  const key = sortKey.value
  const dir = sortDir.value === 'asc' ? 1 : -1
  return [...models.value].sort((a, b) => {
    const va = sortValue(a, key)
    const vb = sortValue(b, key)
    const c = typeof va === 'string' || typeof vb === 'string'
      ? String(va).localeCompare(String(vb), undefined, { numeric: true })
      : (va ?? 0) - (vb ?? 0)
    return c * dir || a.id - b.id // ties keep the list stable by model id
  })
})

function protocolShortLabel(proto) {
  if (proto === 'responses') return t('models.apiProtocolShortResponses')
  if (proto === 'anthropic') return t('models.apiProtocolShortAnthropic')
  return t('models.apiProtocolShortChat')
}

function editProvider(p) {
  providerForm.value = p
    ? { api_protocol: 'chat_completions', ...p }
    : { id: null, name: '', base_url: '', api_key: '', api_key_env: '', api_protocol: 'chat_completions', enabled: true }
}
async function saveProvider() {
  const f = providerForm.value
  try {
    if (f.id) await api.put('/providers/' + f.id, f)
    else await api.post('/providers', f)
    providerForm.value = null
    load()
  } catch (e) {
    error.value = e.message
  }
}
async function removeProvider(p) {
  if (!(await askConfirm({ tone: 'danger', message: t('common.confirmDelete', { name: p.name }) }))) return
  await api.del('/providers/' + p.id)
  load()
}

// The model's prices (ADR 0105), yuan per million tokens, for the estimated
// bill. The dialog fills them from the built-in default price table by model
// ID, again whenever the ID changes, until a price box is typed in; a model
// that already has a price keeps it.
const price = reactive({ touched: false, source: '', timer: 0 })
const priceError = ref('')
async function guessPrice() {
  const f = modelForm.value
  if (!f || price.touched || formMagpie.value) return
  const id = (f.model || '').trim()
  let got = {}
  if (id) {
    try { got = await api.get('/models/price-guess?model=' + encodeURIComponent(id)) } catch { got = {} }
  }
  if (modelForm.value !== f || price.touched) return // closed, or typed in meanwhile
  f.price_input = got.input ?? null
  f.price_output = got.output ?? null
  f.price_cache = got.cache ?? null
  price.source = got.source || ''
}
watch(() => [modelForm.value?.model, modelForm.value?.provider_id], () => {
  clearTimeout(price.timer)
  price.timer = setTimeout(guessPrice, 300)
})
function touchPrice() {
  price.touched = true
  price.source = ''
}
// The price boxes are text boxes, not number ones: a number box takes no
// decimal point typed with a Chinese input method (it gives the full-width
// "。", which the box drops) and reads back "" while half typed. What is
// typed is tidied as it comes: full-width digits and points, and commas,
// become plain ones, anything else goes, and only the first point stays.
function typePrice(key, e) {
  const raw = e.target.value
  let v = raw.replace(/[０-９]/g, (d) => String.fromCharCode(d.charCodeAt(0) - 0xfee0))
    .replace(/[。．｡，,]/g, '.').replace(/[^0-9.]/g, '')
  const dot = v.indexOf('.')
  if (dot >= 0) v = v.slice(0, dot + 1) + v.slice(dot + 1).replace(/\./g, '')
  if (v !== raw) e.target.value = v
  modelForm.value[key] = v
  priceError.value = ''
  touchPrice()
}
const badPrice = (key) => Number.isNaN(priceValue(modelForm.value?.[key]))

function editModel(m) {
  modelForm.value = m
    ? { api_protocol: '', cache_strategy: 'auto', first_token_timeout_s: null, idle_timeout_s: null, ...m }
    // A new model lands in the least preferred tier, wherever that is now.
    : { id: null, provider_id: providers.value[0]?.id, model: '', label: '', tier: 99, context_window: 128000, max_output_tokens: null, concurrency: 0, effort_param: '', effort_value: '', vision: false, api_protocol: '', cache_strategy: 'auto', first_token_timeout_s: null, idle_timeout_s: null, enabled: true, price_input: null, price_output: null, price_cache: null }
  // Each dialog opens with a clean list; the list loads only when asked for.
  avail.open = false; avail.items = []; avail.error = ''; avail.filter = ''; avail.loadedFor = 0
  price.touched = !!m && m.price_input != null
  price.source = ''
  priceError.value = ''
}
// A price box left empty is no price; anything else a number (NaN when it
// is not one, e.g. a lone point).
const priceValue = (v) => (v === '' || v == null ? null : Number(v))
async function saveModel() {
  const f = modelForm.value
  if (['price_input', 'price_output', 'price_cache'].some(badPrice)) {
    priceError.value = t('models.priceInvalid') // shown in the dialog, by the boxes
    return
  }
  const body = {
    provider_id: f.provider_id, model: f.model, label: (f.label || '').trim(),
    tier: Number(f.tier),
    context_window: Number(f.context_window), max_output_tokens: f.max_output_tokens ? Number(f.max_output_tokens) : null,
    concurrency: Math.max(0, Number(f.concurrency) || 0),
    effort_param: f.effort_param || '', effort_value: f.effort_param ? (f.effort_value || '') : '',
    vision: !!f.vision, // ticked by hand only: the test button does not probe it (ADR 0053)
    api_protocol: f.api_protocol || '',
    cache_strategy: f.cache_strategy || 'auto',
    first_token_timeout_s: f.first_token_timeout_s ? Number(f.first_token_timeout_s) : null,
    idle_timeout_s: f.idle_timeout_s ? Number(f.idle_timeout_s) : null,
    enabled: f.enabled,
    price_input: priceValue(f.price_input), price_output: priceValue(f.price_output), price_cache: priceValue(f.price_cache),
  }
  try {
    if (f.id) await api.put('/models/' + f.id, body)
    else await api.post('/models', body)
    modelForm.value = null
    load()
  } catch (e) {
    error.value = e.message
  }
}
async function removeModel(m) {
  if (!(await askConfirm({ tone: 'danger', message: t('common.confirmDelete', { name: m.model }) }))) return
  await api.del('/models/' + m.id)
  load()
}
async function toggleModel(m) {
  await api.put('/models/' + m.id, { ...m, enabled: !m.enabled })
  load()
}
async function resetCooldown(m) {
  await api.post(`/models/${m.id}/reset-cooldown`)
  load()
}
// Long error text (cooldown errors, failed tests) shows in a hover popover
// instead of inline, so a long message cannot stretch the state column and the
// rows around it. Rendered position:fixed at coordinates measured from the
// badge: .table-wrap scrolls horizontally, so an absolutely anchored popover
// would be clipped by it.
const tip = reactive({ open: false, x: 0, y: 0, above: false, title: '', text: '' })
function openTip(e, title, text) {
  const r = e.currentTarget.getBoundingClientRect()
  tip.title = title
  tip.text = text
  const half = Math.min(220, window.innerWidth / 2 - 8) // half of the widest popover
  tip.x = Math.min(Math.max(r.left + r.width / 2, half), window.innerWidth - half)
  tip.above = r.bottom + 140 > window.innerHeight // flip above near the viewport edge
  tip.y = tip.above ? r.top : r.bottom
  tip.open = true
}
function closeTip() {
  tip.open = false
}

async function test(m) {
  tests[m.id] = { busy: true }
  try {
    const r = await api.post(`/models/${m.id}/test`)
    if (!r.ok) tests[m.id] = { ok: false, text: t('models.testFail', { error: r.error }) }
    else if (!r.tool_calling) tests[m.id] = { ok: false, text: t('models.testNoTools', { ms: r.latency_ms }) }
    else tests[m.id] = { ok: true, text: t('models.testOk', { ms: r.latency_ms }) }
  } catch (e) {
    tests[m.id] = { ok: false, text: t('models.testFail', { error: e.message }) }
  }
}
</script>

<template>
  <p v-if="error" class="error-text">{{ error }}</p>

  <div class="card">
    <div class="row" style="margin-bottom: 8px">
      <h2 style="margin: 0">{{ t('models.providers') }}</h2>
      <span class="spacer"></span>
      <button class="ghost" :title="t('modelImport.openHint')" @click="showImport = true">{{ t('modelImport.open') }}</button>
      <button @click="editProvider(null)">{{ t('models.addProvider') }}</button>
    </div>
    <p v-if="!providers.length" class="muted">{{ t('common.none') }}</p>
    <div v-else class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>{{ t('common.name') }}</th>
            <th>{{ t('models.apiProtocol') }}</th>
            <th>{{ t('models.baseUrl') }}</th>
            <th>{{ t('models.apiKey') }}</th>
            <th>{{ t('models.state') }}</th>
            <th class="shrink">{{ t('common.actions') }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="p in providers" :key="p.id">
            <td>{{ p.name }}</td>
            <td><span class="badge">{{ protocolShortLabel(p.api_protocol) }}</span></td>
            <td class="mono">{{ p.base_url }}</td>
            <td class="mono">{{ p.api_key || (p.api_key_env ? '$' + p.api_key_env : '—') }}</td>
            <td><span class="badge" :class="p.enabled ? 'available' : 'disabled'">{{ p.enabled ? t('common.enabled') : t('common.disabled') }}</span></td>
            <td class="nowrap shrink">
              <div class="row" style="flex-wrap: nowrap">
                <button class="ghost" @click="editProvider(p)">{{ t('common.edit') }}</button>
                <button class="danger" @click="removeProvider(p)">{{ t('common.delete') }}</button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <div class="row" style="margin-bottom: 4px">
      <h2 style="margin: 0">{{ t('models.models') }}</h2>
      <span class="spacer"></span>
      <button :disabled="!providers.length" @click="editModel(null)">{{ t('models.addModel') }}</button>
    </div>
    <p class="hint" style="margin-bottom: 4px">{{ providers.length ? t('models.tierHint') : t('models.noProviders') }}</p>
    <p class="hint" style="margin-bottom: 8px">{{ t('models.sortHint') }}</p>
    <p v-if="!models.length" class="muted">{{ t('common.none') }}</p>
    <div v-else class="table-wrap">
      <table>
        <thead>
          <tr>
            <th v-for="col in SORT_COLS" :key="col.key" class="sortable" @click="setSort(col.key)">
              {{ t(col.label) }}
              <span v-if="sortKey === col.key" class="sort-ind">{{ sortDir === 'asc' ? '▲' : '▼' }}</span>
            </th>
            <th class="shrink">{{ t('common.actions') }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="m in sortedModels" :key="m.id">
            <td class="nowrap">{{ m.tier }} <span class="muted small">· {{ t('models.tierN', { n: tiers[m.tier] }) }}</span></td>
            <td class="mono">{{ m.model }}<span v-if="m.vision" class="vision-badge" :title="t('models.vision')">🖼</span></td>
            <td>{{ m.provider_name }}</td>
            <td>{{ m.context_window.toLocaleString() }}</td>
            <td><span v-if="m.concurrency" class="nowrap">{{ m.concurrency.toLocaleString() }}</span><span v-else class="muted">{{ t('models.noLimit') }}</span></td>
            <td><span v-if="m.effort_param" class="mono small nowrap">{{ m.effort_param }}={{ m.effort_value }}</span><span v-else class="muted">{{ t('models.effortDefault') }}</span></td>
            <td>
              <span v-if="!m.enabled" class="badge disabled">{{ t('common.disabled') }}</span>
              <span v-else-if="!m.provider_enabled" class="badge disabled">{{ t('models.providerDisabled') }}</span>
              <span v-else-if="m.cooldown_until" class="badge cooling tip-host"
                    @mouseenter="m.last_error && openTip($event, t('models.lastError'), m.last_error)"
                    @mouseleave="closeTip">{{ t('models.cooling', { time: fmtTime(m.cooldown_until) }) }}</span>
              <span v-else class="badge available">{{ t('models.available') }}</span>
              <div v-if="tests[m.id]?.ok" class="small ok-text">{{ tests[m.id].text }}</div>
              <!-- A failed test shows only a short badge here; the full error opens on hover. -->
              <div v-else-if="tests[m.id]?.text">
                <span class="badge failed tip-host" @mouseenter="openTip($event, t('models.test'), tests[m.id].text)"
                      @mouseleave="closeTip">{{ t('models.testFailShort') }}</span>
              </div>
            </td>
            <td class="nowrap shrink">
              <div class="row" style="flex-wrap: nowrap">
                <button class="ghost" :disabled="tests[m.id]?.busy" @click="test(m)">{{ tests[m.id]?.busy ? t('models.testing') : t('models.test') }}</button>
                <button v-if="m.cooldown_until" class="ghost" @click="resetCooldown(m)">{{ t('models.resetCooldown') }}</button>
                <button class="ghost" @click="toggleModel(m)">{{ m.enabled ? t('common.disable') : t('common.enable') }}</button>
                <button class="ghost" @click="editModel(m)">{{ t('common.edit') }}</button>
                <button class="danger" @click="removeModel(m)">{{ t('common.delete') }}</button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>

  <!-- Forms close with Cancel or Save only: a click outside must not throw away what was typed. -->
  <div v-if="providerForm" class="modal-mask">
    <form class="modal" @submit.prevent="saveProvider">
      <h2>{{ providerForm.id ? t('common.edit') : t('models.addProvider') }}</h2>
      <label class="field"><span>{{ t('common.name') }}</span><input v-model="providerForm.name" required /></label>
      <label class="field">
        <span>{{ t('models.apiProtocol') }}</span>
        <select v-model="providerForm.api_protocol">
          <option value="chat_completions">{{ t('models.apiProtocolChat') }}</option>
          <option value="responses">{{ t('models.apiProtocolResponses') }}</option>
          <option value="anthropic">{{ t('models.apiProtocolAnthropic') }}</option>
        </select>
        <p class="hint">{{ t('models.apiProtocolProviderHint') }}</p>
      </label>
      <label class="field"><span>{{ t('models.baseUrl') }}</span><input v-model="providerForm.base_url" required placeholder="https://api.example.com/v1" /></label>
      <label class="field">
        <span>{{ t('models.apiKey') }}</span>
        <input v-model="providerForm.api_key" autocomplete="off" />
        <p class="hint">{{ t('models.apiKeyHint') }}</p>
      </label>
      <label class="field">
        <span>{{ t('models.apiKeyEnv') }}</span>
        <input v-model="providerForm.api_key_env" placeholder="OPENAI_API_KEY" />
        <p class="hint">{{ t('models.apiKeyEnvHint') }}</p>
      </label>
      <label class="row" style="margin-bottom: 16px"><input v-model="providerForm.enabled" type="checkbox" /> {{ t('common.enabled') }}</label>
      <div class="row">
        <span class="spacer"></span>
        <button type="button" class="ghost" @click="providerForm = null">{{ t('common.cancel') }}</button>
        <button type="submit">{{ t('common.save') }}</button>
      </div>
    </form>
  </div>

  <div v-if="modelForm" class="modal-mask">
    <form class="modal" @submit.prevent="saveModel" @click="avail.open = false">
      <h2>{{ modelForm.id ? t('common.edit') : t('models.addModel') }}</h2>
      <label class="field">
        <span>{{ t('models.provider') }}</span>
        <select v-model="modelForm.provider_id" required @change="onProviderChange">
          <option v-for="p in providers" :key="p.id" :value="p.id">{{ p.name }}</option>
        </select>
      </label>
      <div class="field avail-wrap" @click.stop>
        <span class="field-label">{{ t('models.modelId') }}</span>
        <span class="avail-cols">
          <span class="avail-row">
            <input v-model="modelForm.model" required />
            <button type="button" class="ghost" :disabled="avail.busy" @click="loadAvailable()">
              {{ avail.busy ? t('models.availLoading') : t('models.availShow') }}
            </button>
          </span>
          <div v-if="avail.open" class="avail-menu">
            <div class="avail-head">
              <input v-model="avail.filter" :placeholder="t('models.availFilter')" class="avail-filter" />
              <button type="button" class="ghost" @click="avail.open = false">{{ t('common.cancel') }}</button>
            </div>
            <p v-if="avail.error" class="error-text avail-msg">
              {{ avail.error }}
              <button type="button" class="ghost" :disabled="avail.busy" @click="loadAvailable()">{{ t('models.availRetry') }}</button>
            </p>
            <p v-else-if="avail.busy" class="hint avail-msg">{{ t('models.availLoading') }}</p>
            <p v-else-if="!avail.items.length" class="hint avail-msg">{{ t('models.availEmpty') }}</p>
            <p v-else-if="!availFiltered.length" class="hint avail-msg">{{ t('models.availNoMatch') }}</p>
            <div v-else class="avail-list">
              <button v-for="id in availFiltered" :key="id" type="button" class="avail-item mono"
                      :class="{ picked: id === modelForm.model }" @click="pickAvailable(id)">{{ id }}</button>
            </div>
          </div>
        </span>
      </div>
      <div class="grid2">
        <label class="field">
          <span>{{ t('models.tier') }}</span>
          <input v-model="modelForm.tier" type="number" min="1" max="99" step="1" required />
        </label>
        <label class="field">
          <span>{{ t('models.contextWindow') }}</span>
          <input v-model="modelForm.context_window" type="number" min="1" required />
        </label>
      </div>
      <p class="hint" style="margin: -6px 0 12px">{{ t('models.tierHint') }}</p>
      <div class="grid2">
        <label class="field">
          <span>{{ t('models.maxOutput') }} <span class="muted small">({{ t('models.optional') }})</span></span>
          <input v-model="modelForm.max_output_tokens" type="number" min="1" />
        </label>
        <label class="field">
          <span>{{ t('models.concurrency') }}</span>
          <input v-model="modelForm.concurrency" type="number" min="0" />
        </label>
      </div>
      <div class="grid2">
        <label class="field">
          <span>{{ t('models.effortParam') }}</span>
          <select v-model="modelForm.effort_param" @change="onEffortParamChange">
            <option value="">{{ t('models.effortNone') }}</option>
            <option v-for="(values, param) in EFFORT_PARAMS" :key="param" :value="param">{{ param }}</option>
          </select>
        </label>
        <label class="field">
          <span>{{ t('models.effort') }}</span>
          <select v-model="modelForm.effort_value" :disabled="!modelForm.effort_param">
            <option value="">—</option>
            <option v-for="v in EFFORT_PARAMS[modelForm.effort_param] || []" :key="v" :value="v">{{ effortLabel(v) }}</option>
          </select>
        </label>
      </div>
      <div class="grid2">
        <label class="field">
          <span>{{ t('models.apiProtocol') }} <span class="muted small">({{ t('models.optional') }})</span></span>
          <select v-model="modelForm.api_protocol">
            <option value="">{{ t('models.apiProtocolInherit') }}</option>
            <option value="chat_completions">{{ t('models.apiProtocolChat') }}</option>
            <option value="responses">{{ t('models.apiProtocolResponses') }}</option>
            <option value="anthropic">{{ t('models.apiProtocolAnthropic') }}</option>
          </select>
          <p class="hint">{{ t('models.apiProtocolModelHint') }}</p>
        </label>
        <label class="field">
          <span>{{ t('models.cacheStrategy') }}</span>
          <select v-model="modelForm.cache_strategy">
            <option value="auto">{{ t('models.cacheStrategyAuto') }}</option>
            <option value="openai_key">{{ t('models.cacheStrategyOpenaiKey') }}</option>
            <option value="anthropic">{{ t('models.cacheStrategyAnthropic') }}</option>
            <option value="off">{{ t('models.cacheStrategyOff') }}</option>
          </select>
          <p class="hint">{{ t('models.cacheStrategyHint') }}</p>
        </label>
      </div>
      <div class="grid2">
        <label class="field">
          <span>{{ t('models.firstTokenTimeout') }} <span class="muted small">({{ t('models.optional') }})</span></span>
          <input v-model="modelForm.first_token_timeout_s" type="number" min="1" step="any" />
        </label>
        <label class="field">
          <span>{{ t('models.idleTimeout') }} <span class="muted small">({{ t('models.optional') }})</span></span>
          <input v-model="modelForm.idle_timeout_s" type="number" min="1" step="any" />
        </label>
      </div>
      <p class="hint" style="margin: -6px 0 12px">{{ t('models.timeoutOverrideHint') }}</p>
      <span class="field-label" style="display: block; font-weight: 600; margin-bottom: 4px">{{ t('models.price', { unit }) }}</span>
      <p v-if="formMagpie" class="hint" style="margin: 0 0 12px">{{ t('models.priceMagpieHint') }}</p>
      <template v-else>
      <div class="price-grid">
        <label class="field">
          <span>{{ t('models.priceInput') }}</span>
          <input :value="modelForm.price_input ?? ''" type="text" inputmode="decimal" autocomplete="off" spellcheck="false"
                 :aria-invalid="badPrice('price_input')" @input="typePrice('price_input', $event)" />
        </label>
        <label class="field">
          <span>{{ t('models.priceOutput') }}</span>
          <input :value="modelForm.price_output ?? ''" type="text" inputmode="decimal" autocomplete="off" spellcheck="false"
                 :aria-invalid="badPrice('price_output')" @input="typePrice('price_output', $event)" />
        </label>
        <label class="field">
          <span>{{ t('models.priceCache') }}</span>
          <input :value="modelForm.price_cache ?? ''" type="text" inputmode="decimal" autocomplete="off" spellcheck="false"
                 :aria-invalid="badPrice('price_cache')" @input="typePrice('price_cache', $event)" />
        </label>
      </div>
      <p v-if="priceError" class="error-text" style="margin: -6px 0 12px">{{ priceError }}</p>
      <p v-else-if="price.source" class="hint ok-text" style="margin: -6px 0 12px">{{ t('models.priceGuessed', { source: price.source }) }}</p>
      </template>
      <div class="row" style="margin-bottom: 4px; gap: 20px">
        <label class="row"><input v-model="modelForm.enabled" type="checkbox" /> {{ t('common.enabled') }}</label>
        <label class="row" :title="t('models.visionHint')"><input v-model="modelForm.vision" type="checkbox" /> {{ t('models.vision') }}</label>
      </div>
      <p class="hint" style="margin: 0 0 16px">{{ t('models.visionHint') }}</p>
      <div class="row">
        <span class="spacer"></span>
        <button type="button" class="ghost" @click="modelForm = null">{{ t('common.cancel') }}</button>
        <button type="submit">{{ t('common.save') }}</button>
      </div>
    </form>
  </div>

  <ModelImport v-if="showImport" @close="showImport = false" @imported="load" />

  <!-- Error popover: fixed to the viewport at coordinates taken from the hovered
       badge, so the table's overflow can neither clip it nor grow a scrollbar. -->
  <div v-if="tip.open" class="tip-pop" :class="{ above: tip.above }" :style="{ left: tip.x + 'px', top: tip.y + 'px' }">
    <strong>{{ tip.title }}</strong>
    <span class="tip-text">{{ tip.text }}</span>
  </div>
</template>
