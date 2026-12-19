// A grouped plan report stores each timeline as its own JSON script. Older
// reports and invocation traces carry a single document with zero or more views.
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
  if (tab === "tasks") {
    next.set("tab", tab);
    const current = new URLSearchParams(location.hash.slice(1));
    if (name === current.get("plan") && current.has("compare")) next.set("compare", current.get("compare"));
  }
  location.hash = next.toString();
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
  if (label === focusedPicker) select.focus({preventScroll: true});
}

function differingLayoutAxes(layouts, variants) {
  const specs = new Map(variants.map(c => [c.layout, c.settings.parallelism]));
  const paths = new Map();
  function compare(path, values) {
    const objects = values.filter(v => v != null);
    if (objects.length && objects.every(v => typeof v === "object" && !Array.isArray(v))) {
      const keys = new Set(objects.flatMap(Object.keys));
      if (keys.size) {
        for (const key of [...keys].sort()) compare([...path, key], values.map(v => v?.[key]));
        return;
      }
    }
    if (new Set(values.map(v => JSON.stringify(v))).size > 1) {
      paths.set(JSON.stringify(path), path);
    }
  }
  for (const label of new Set(layouts.values())) {
    const group = [...layouts].filter(([, name]) => name === label).map(([id]) => specs.get(id));
    if (group.length > 1) compare([], group);
  }
  function title(path) {
    if (path.join(".") === "default_parameter_storage.min_shard_bytes") return "Minimum shard size";
    const name = path.map(key => key.includes(".") || key.includes("*") ? key : key.replaceAll("_", " ")).join(" · ");
    return name.charAt(0).toUpperCase() + name.slice(1);
  }
  function field(path, spec) {
    const v = path.reduce((record, key) => record?.[key], spec);
    if (v === undefined) return "Unset";
    if (v === null) return "Default";
    if (path.at(-1) === "min_shard_bytes" && typeof v === "number") {
      for (const [unit, bytes] of [["GiB", 2 ** 30], ["MiB", 2 ** 20], ["KiB", 1024]]) {
        if (v > 0 && v % bytes === 0) return (v / bytes).toLocaleString() + " " + unit;
      }
      return v.toLocaleString() + " B";
    }
    return typeof v === "object" ? JSON.stringify(v) : String(v);
  }
  return new Map([...specs].map(([id, spec]) => [
    id, Object.fromEntries([...paths.values()].map(path => [title(path), field(path, spec)])),
  ]));
}

function bestCase(cases) {
  // A communication assumption is meaningful only within its own scenario.
  const feasible = cases.filter(c => c.error == null && c.estimated_step_seconds != null);
  const winners = feasible.filter(c => !c.alternative);
  const eligible = winners.length ? winners : feasible;
  const measured = eligible.filter(c => c.scenario === "measured");
  const pool = measured.length ? measured : eligible.filter(c => c.scenario === eligible[0]?.scenario);
  return pool.slice().sort((a, b) => a.estimated_step_seconds - b.estimated_step_seconds
    || a.name.localeCompare(b.name))[0] || cases.find(c => !c.error) || cases[0];
}

const variant = variants.find(c => c.name === route.get("plan")) || bestCase(variants);
if (variant) {
  const root = document.getElementById("cases");
  root.className = "panel";
  if (variant.timing_assumptions) {
    const timing = element("details", null, root);
    element("summary", "Timing assumptions · " + variant.scenario, timing);
    for (const line of variant.timing_assumptions) element("p", line, timing);
  }
  const filters = element("div", null, root); filters.className = "pickers";
  const budget = c => c.settings.memory.device_gib + " GiB GPU · " + c.settings.memory.spill_gib + " GiB spill";
  const choose = c => navigate(c.name, null, null);
  const layouts = new Map();
  for (const c of variants) {
    if (layouts.has(c.layout)) continue;
    if (report.layout_labels?.[c.layout]) {
      layouts.set(c.layout, report.layout_labels[c.layout]);
      continue;
    }
    const p = c.settings.parallelism;
    if (!p) { layouts.set(c.layout, c.layout); continue; }
    const rules = Object.values(p.parameter_placements || {}).filter(rule => rule.kind === "Sharded");
    const ranks = p.ranks_per_replica * p.num_replicas;
    const compute = rules.length ? rules.length + " sharded parameter " + (rules.length === 1 ? "rule" : "rules")
      : p.default_parameter_placement?.kind === "Sharded" ? "Sharded compute" : "Replicated compute";
    layouts.set(c.layout, ranks + (ranks === 1 ? " rank" : " ranks") + " · " + compute
      + (p.num_replicas > 1 ? " · " + p.num_replicas + " replicas" : ""));
  }
  const layoutAxes = differingLayoutAxes(layouts, variants);
  const policy = p => p ? [p.name, ...Object.entries(p.config || {}).map(([key, v]) => key + "=" + JSON.stringify(v))].join(" · ") : "Default";
  const hasResolutions = variants.some(c => c.settings.resolution);
  const percentage = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1});
  function resolutionLabel(name) {
    if (!hasResolutions) return "";
    if (!name) return "Automatic";
    const share = /^recompute_(\d+)(?:of(\d+))?(?:_[a-f\d]+)?$/.exec(name);
    if (!share) return name;
    return percentage.format(Number(share[1]) / Number(share[2] || 1)) + " of flexible groups";
  }
  function axes(c) {
    const s = c.settings, b = s.build || {}, p = b.build || {};
    const counts = s.recomputation || {};
    const retention = [...new Set(Object.values(counts).map(row =>
      Object.entries(row).sort().map(([name, n]) => n + " " + name).join(", ")))].join(" / ");
    return {
      Communication: c.scenario, "Per-worker budget": budget(c),
      Layout: layouts.get(c.layout), ...layoutAxes.get(c.layout),
      Microbatch: b.microbatch_size?.toLocaleString(), "Stage Partitioning": policy(p.partition),
      Chunking: policy(p.chunking), "Graph-pair policy": policy(p.graph_pair_policy),
      "Passes × breadth": s.data_ordering && s.data_ordering.depth + " × " + s.data_ordering.breadth,
      Recompute: [resolutionLabel(s.resolution), retention].filter(Boolean).join(" · "),
      "Tail saves": s.search?.tail_save_counts?.join(", "),
      "Optimizer order": {stage_interleaved: "Stage interleaved", stage_delayed: "Stage delayed", tail: "Tail"}[s.optimizer_ordering] ?? s.optimizer_ordering,
    };
  }
  const values = new Map(variants.map(c => [c, axes(c)]));
  const columns = Object.keys(values.get(variant)).filter(k =>
    new Set([...values.values()].map(row => row[k])).size > 1);
  let subset = variants;
  for (const column of columns) {
    const available = subset;
    const value = c => String(values.get(c)[column] ?? "—");
    const choices = [...new Set(available.map(value))];
    if (column === "Microbatch" || column === "Passes × breadth") {
      choices.sort((a, b) => a.localeCompare(b, undefined, {numeric: true}));
    }
    picker(filters, column, choices.map(v => [v, v]), value(variant),
      v => choose(bestCase(available.filter(c => value(c) === v))));
    subset = subset.filter(c => value(c) === value(variant));
  }
  picker(filters, "Plan", subset.map(c => [c.name, c.name]), variant.name,
    v => choose(subset.find(c => c.name === v)));
  if (!filters.children.length) filters.remove();
  const identity = element("div", null, root); identity.className = "case-identity";
  element("span", "Plan name", identity);
  const title = element("h2", variant.name, identity); title.className = "case-name";
  if (variant.error) element("p", variant.error, root);
  if (variants.length > 1) {
    const details = element("details", null, root);
    details.open = comparisonState.open ?? report.expand_comparison ?? false;
    element("summary", "Compare plans (" + variants.length + ")", details);
    const search = report.expand_comparison ? element("div", null, details) : null;
    const scroll = element("div", null, details); scroll.className = "case-comparison";
    const table = element("table", null, scroll);
    const head = element("tr", null, element("thead", null, table));
    const body = element("tbody", null, table);
    const names = variants.filter(c => !c.alternative).map(c => c.name).sort((a, b) => b.length - a.length);
    const baseName = c => names.find(name => c.name === name || c.name.startsWith(name + "--")) || c.name;
    const namedCases = new Set(variants.map(baseName)).size > 1;
    const headers = ["Full update", ...(namedCases ? ["Case name"] : []), ...columns, "Status"].map(k => element("th", k, head));
    const ordered = [...variants].sort((a, b) =>
      (a.scenario !== "measured") - (b.scenario !== "measured") || a.scenario.localeCompare(b.scenario)
      || a.settings.memory.device_gib - b.settings.memory.device_gib
      || a.settings.memory.spill_gib - b.settings.memory.spill_gib
      || Number(a.alternative) - Number(b.alternative)
      || (a.estimated_step_seconds ?? Infinity) - (b.estimated_step_seconds ?? Infinity)
      || a.name.localeCompare(b.name));
    const normalize = str => str.toLocaleLowerCase().replaceAll(",", "");
    const searchable = ordered.map(c => {
      const row = element("tr", null, body);
      if (c === variant) row.setAttribute("aria-current", "true");
      const seconds = c.estimated_step_seconds;
      let time = "Details";
      if (seconds != null) time = seconds < 1 ? (1000 * seconds).toFixed(2) + " ms" : seconds.toFixed(3) + " s";
      const link = element("a", time, element("td", null, row));
      link.title = c.name;
      link.setAttribute("aria-label", time + " · " + c.name);
      link.href = "#" + new URLSearchParams({plan: c.name});
      if (namedCases) element("td", baseName(c), row);
      columns.forEach(k => element("td", values.get(c)[k] ?? "—", row));
      element("td", c.error || (c.alternative ? "Alternative" : "Winner"), row);
      const cells = [...row.cells].map(cell => cell.textContent);
      const text = [c.name, c.settings.resolution, c.settings.optimizer_ordering, ...Object.values(values.get(c)), ...cells].join(" ");
      return {row, text: normalize(text), values: cells};
    });
    function filter(query) {
      const terms = normalize(query).trim().split(/\s+/).filter(Boolean);
      const matches = searchable.filter(item => {
        item.row.hidden = !terms.every(term => item.text.includes(term));
        return !item.row.hidden;
      });
      // Full-update times link to schedules. All other columns describe differences.
      headers.slice(1).forEach((header, index) => {
        const i = index + 1;
        const same = new Set(matches.map(item => item.values[i])).size <= 1;
        header.hidden = same;
        for (const item of matches) item.row.cells[i].hidden = same;
      });
      table.classList.toggle("compact-columns", headers.filter(header => !header.hidden).length <= 3);
      return terms.length ? matches.length + " of " + ordered.length : "";
    }
    if (search) {
      search.className = "case-search";
      const label = element("label", "Filter plans", search); label.htmlFor = "case-query";
      const input = element("input", null, search); input.type = "search"; input.id = label.htmlFor;
      input.placeholder = "Layout, microbatch, or plan name";
      const count = element("output", "", search); count.setAttribute("aria-live", "polite");
      input.value = comparisonState.query;
      input.oninput = () => { count.textContent = filter(input.value); };
      count.textContent = filter(input.value);
    } else {
      filter("");
    }
    scroll.scrollTop = comparisonState.scroll;
  }
}
const caseData = variant && document.getElementById("case-" + variants.indexOf(variant));
if (variant && !caseData) return;
const DOCUMENT = await loadCase(caseData);
if (signal.aborted) return;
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
