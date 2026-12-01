// A grouped plan report stores each timeline as its own JSON script. Older
// reports and invocation traces carry a single document with zero or more views.
const report = JSON.parse(document.getElementById("data").textContent);
const variants = report.variants || [];
const oldView = /^#view-(\d+)(-tasks)?$/.exec(location.hash);
const route = new URLSearchParams(location.hash.slice(1));
let tab = oldView?.[2] || route.get("tab") === "tasks" ? "tasks" : "timeline";

function element(tag, text, parent) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  parent.appendChild(node);
  return node;
}

function navigate(name, index, candidateId) {
  const next = new URLSearchParams();
  if (name != null) next.set("plan", name);
  if (index != null) next.set("view", index);
  if (candidateId != null) next.set("candidate", candidateId);
  if (tab === "tasks") next.set("tab", tab);
  location.hash = next.toString();
  location.reload();
}

function picker(parent, label, items, selectedValue, changed) {
  if (items.length < 2) return;
  const field = element("label", null, parent);
  element("span", label, field);
  const select = element("select", null, field);
  for (const [value, title] of items) {
    const option = element("option", title, select);
    option.value = value;
    option.selected = value === selectedValue;
  }
  select.onchange = () => changed(select.value);
}

function bestCase(cases) {
  // A communication assumption is meaningful only within its own scenario.
  const eligible = cases.filter(c => c.error == null && !c.alternative && c.estimated_step_seconds != null);
  const measured = eligible.filter(c => c.scenario === "measured");
  const pool = measured.length ? measured : eligible.filter(c => c.scenario === eligible[0]?.scenario);
  return pool.slice().sort((a, b) => a.estimated_step_seconds - b.estimated_step_seconds
    || a.name.localeCompare(b.name))[0] || cases.find(c => !c.error) || cases[0];
}

const variant = variants.find(c => c.name === route.get("plan")) || bestCase(variants);
if (variant) {
  const root = document.getElementById("cases");
  root.className = "panel";
  const filters = element("div", null, root); filters.className = "pickers";
  const budget = c => c.settings.memory.device_gib + " GiB GPU · " + c.settings.memory.spill_gib + " GiB spill";
  const choose = c => navigate(c.name, null, null);
  let subset = variants;
  for (const [label, key] of [["Communication", c => c.scenario], ["Per-worker budget", budget]]) {
    const available = subset;
    const values = [...new Set(available.map(key))];
    picker(filters, label, values.map(v => [v, v]), key(variant),
      v => choose(bestCase(available.filter(c => key(c) === v))));
    subset = subset.filter(c => key(c) === key(variant));
  }
  picker(filters, "Plan", subset.map(c => [c.name, c.name]), variant.name,
    v => choose(subset.find(c => c.name === v)));
  if (!filters.children.length) filters.remove();
  const title = element("h2", variant.name, root); title.className = "case-name";
  if (variant.error) element("p", variant.error, root);
  const policy = p => p ? [p.name, ...Object.entries(p.config || {}).map(([key, v]) => key + "=" + JSON.stringify(v))].join(" · ") : "Default";
  function axes(c) {
    const s = c.settings, b = s.build || {}, p = b.build || {};
    const counts = s.recomputation || {};
    const retention = [...new Set(Object.values(counts).map(row =>
      Object.entries(row).sort().map(([name, n]) => n + " " + name).join(", ")))].join(" / ");
    return {
      Communication: c.scenario, "Per-worker budget": budget(c),
      Layout: c.layout, Microbatch: b.microbatch_size?.toLocaleString(), "Stage Partitioning": policy(p.partition),
      Chunking: policy(p.chunking), "Graph-pair policy": policy(p.graph_pair_policy),
      Recompute: retention, "Tail saves": s.search?.tail_save_counts?.join(", "),
      "Passes × breadth": s.data_ordering && s.data_ordering.depth + " × " + s.data_ordering.breadth,
      "Optimizer order": s.optimizer_ordering,
    };
  }
  if (variants.length > 1) {
    const details = element("details", null, root);
    element("summary", "Compare plans (" + variants.length + ")", details);
    const values = variants.map(axes);
    const cols = Object.keys(values[0]).filter(k => new Set(values.map(row => row[k])).size > 1);
    const table = element("table", null, element("div", null, details));
    table.parentNode.className = "scroll";
    const head = element("tr", null, table);
    ["Plan", ...cols, "Full update", "Status"].forEach(k => element("th", k, head));
    variants.forEach((c, i) => {
      const row = element("tr", null, table);
      const link = element("a", c.name, element("td", null, row));
      link.href = "#" + new URLSearchParams({plan: c.name});
      link.onclick = e => { e.preventDefault(); choose(c); };
      cols.forEach(k => element("td", values[i][k] ?? "—", row));
      element("td", c.estimated_step_seconds == null ? "—" : c.estimated_step_seconds.toFixed(3) + " s", row);
      element("td", c.error || (c.alternative ? "Alternative" : "Selected"), row);
    });
  }
}
const caseData = variant && document.getElementById("case-" + variants.indexOf(variant));
if (variant && !caseData) return;
const DOCUMENT = caseData ? JSON.parse(caseData.textContent) : report;
const rows = DOCUMENT.rows || [];
const candidates = rows.filter(row => row.kind === "candidate").map(row => row.values);
const views = DOCUMENT.views || [];
const runtime = DOCUMENT.kind === "runtime_trace";
function owns(candidate, view) {
  return candidate.workers.some(w => w.rank === view.rank && [w.main, w.masked, w.optimizer].includes(view.id));
}
function fullUpdate(c) {
  const limits = rows.find(r => r.kind === "batch" && r.values.index === c.batch)?.values.limits;
  const caps = Object.entries(c.scheduled_capacities || {});
  return limits && caps.length && caps.every(([k, v]) => limits[k] === v);
}
function defaultCandidate() {
  const steps = candidates.filter(c => c.operation.operation === "step" && c.batch === 0);
  const sameOutputs = steps.filter(c => JSON.stringify(c.operation) === JSON.stringify(steps[0]?.operation));
  const complete = sameOutputs.filter(fullUpdate);
  return complete.sort((a, b) => a.simulated_seconds - b.simulated_seconds)[0]
    || sameOutputs[0] || candidates[0];
}
const requestedIndex = oldView ? +oldView[1] : Number(route.get("view") ?? -1);
const preferred = defaultCandidate();
const defaultIndex = preferred ? views.findIndex(v => v.mode === "fresh" &&
  preferred.workers.some(w => w.rank === v.rank && w.main === v.id)) : 0;
const selected = Number.isInteger(requestedIndex) && requestedIndex >= 0 && requestedIndex < views.length
  ? requestedIndex : Math.max(0, defaultIndex);
const chosenView = views[selected];
const candidate = chosenView && [candidates.find(c => c.id === route.get("candidate")), preferred, ...candidates]
  .find(c => c && owns(c, chosenView));
const DATA = chosenView?.data || DOCUMENT;
function openView(index, id = candidate?.id) {
  navigate(variant?.name, index, id);
}
function viewPickers(parent) {
  if (views.length < 2) return;
  if (runtime) {
    picker(parent, "Timing", views.map((v, i) => [String(i), v.mode]), String(selected), v => openView(+v));
    return;
  }
  if (candidates.length > 1) {
    const label = c => {
      const build = rows.find(r => r.kind === "build_case" && r.values.index === c.case)?.values;
      const parts = [c.operation.operation, c.count + " × " + (build?.microbatch_size?.toLocaleString() ?? "microbatch")];
      if (c.ordering) parts.push(c.ordering.depth + " × " + c.ordering.breadth + " traversal");
      parts.push((c.simulated_seconds * 1000).toFixed(1) + " ms");
      return parts.join(" · ");
    };
    picker(parent, "Schedule", candidates.map(c => [c.id, label(c)]), candidate?.id,
      id => {
        const c = candidates.find(c => c.id === id);
        const same = views.findIndex(v => owns(c, v) && v.rank === chosenView.rank && v.mode === chosenView.mode);
        openView(same >= 0 ? same : views.findIndex(v => owns(c, v)), id);
      });
  }
  const scoped = candidate ? views.filter(v => owns(candidate, v)) : views;
  const ranks = [...new Set(scoped.map(v => v.rank))].sort((a, b) => a - b);
  picker(parent, "Rank", ranks.map(r => [String(r), String(r)]), String(chosenView.rank), rank => {
    const matching = scoped.filter(v => v.rank === +rank);
    openView(views.indexOf(matching.find(v => v.mode === chosenView.mode) || matching[0]));
  });
  const rank = scoped.filter(v => v.rank === chosenView.rank);
  const worker = candidate?.workers.find(w => w.rank === chosenView.rank);
  picker(parent, "Execution path", rank.map(v => [
    String(views.indexOf(v)), (worker?.optimizer === v.id ? "Optimizer · " : "") + v.mode,
  ]), String(selected), v => openView(+v));
}
