// The task grid shares the stage and microbatch coordinates of the compute timeline.
if (ALTERNATIVES.map) {
  const grid = ALTERNATIVES.map;
  const panel = make("div", null, root, "panel map");
  const head = make("div", null, panel, "head");
  make("h2", "Model stages", head);
  make("span", grid.rows.length + (grid.rows.length === 1 ? " stage" : " stages") + " · " + grid.columns.length
    + (grid.columns.length === 1 ? " microbatch" : " microbatches"), head, "meta");
  make("p", "Build can split a model block into several stages that the planner schedules separately.", panel, "meta");
  const legend = make("div", null, panel, "legend");
  const options = [...new Set(["save", "recompute", ...ALTERNATIVES.options])].filter(name => ALTERNATIVES.options.includes(name));
  for (const name of options) {
    make("span", human(name), legend).style.setProperty("--c", optionColor(name));
  }
  function fixedLabel(cell) {
    const phases = [...new Set(cell.fixed.map(i => ALTERNATIVES.single[i].phase))];
    return phases.length === 1 ? human(phases[0]) + " only" : phases.map(human).join(" + ");
  }
  const fixedLabels = new Set(grid.rows.flatMap(row => row.cells.filter(cell => cell?.fixed).map(fixedLabel)));
  for (const label of fixedLabels) make("span", label, legend).style.setProperty("--c", PALETTE.control);
  const controls = make("div", null, panel, "grid-controls");
  const visits = {forward: new Map(), backward: new Map()};
  for (const [, , phase, , , coordinate] of DATA.compute || []) {
    const order = visits[phase];
    if (!order || !Array.isArray(coordinate)) continue;
    const key = coordinate.join(",");
    if (!order.has(key)) order.set(key, coordinate);
  }
  const phases = Object.keys(visits).filter(phase => visits[phase].size > 1);
  let phase = phases[0];
  if (phase) {
    const field = make("select", null, make("label", "Traversal", controls));
    for (const name of phases) make("option", human(name), field).value = name;
    field.onchange = () => { phase = field.value; drawGrid(); };
  }

  const compact = [];
  for (const row of grid.rows) {
    const forms = JSON.stringify(row.cells.map(cell => cell?.fixed ?? cell?.[1] ?? null)), last = compact.at(-1);
    if (last?.forms === forms && row.row === last.members.at(-1).row + 1) last.members.push(row);
    else compact.push({forms, members: [row]});
  }
  let expanded = false;
  if (compact.length < grid.rows.length) {
    const label = make("label", null, controls);
    const check = make("input", null, label);
    check.type = "checkbox";
    label.append("Expand stages");
    check.onchange = () => { expanded = check.checked; drawGrid(); };
  }

  function same(a, b) { return JSON.stringify(a) === JSON.stringify(b); }
  function describes(row, settings) {
    return row.operation && row.batch === 0 && row.count === settings.microbatch_count
      && same(row.operation, settings.operation) && same(row.ordering, settings.data_ordering);
  }
  const main = candidate?.workers.find(w => w.rank === chosenView?.rank)?.main;
  const peers = variant && candidate && chosenView?.id === main && fullUpdate(candidate) && describes(candidate, variant.settings)
    ? variants.filter(c => c !== variant && c.estimated_step_seconds != null && !c.error
      && same(c.settings.build, variant.settings.build) && same(c.settings.operation, variant.settings.operation)
      && same(c.settings.global_batch, variant.settings.global_batch) && c.settings.microbatch_count === candidate.count)
      .sort((a, b) => a.estimated_step_seconds - b.estimated_step_seconds) : [];
  if (!peers.some(c => c.name === comparedPlan)) comparedPlan = null;

  if (peers.length) {
    const select = make("select", null, make("label", "Compare with", controls));
    make("option", "Choose a plan", select).value = "";
    const labels = peers.map(c => {
      const order = c.settings.data_ordering;
      return [report.layout_labels?.[c.layout], order && order.depth + " × " + order.breadth,
        c.settings.resolution?.replaceAll("_", " "), (c.estimated_step_seconds * (c.estimated_step_seconds < 1 ? 1000 : 1)).toFixed(3)
          + (c.estimated_step_seconds < 1 ? " ms" : " s")].filter(Boolean).join(" · ");
    });
    peers.forEach((c, index) => {
      const caption = labels[index];
      const option = make("option", labels.indexOf(caption) === labels.lastIndexOf(caption) ? caption : caption + " · " + c.name, select);
      option.value = c.name;
      option.title = c.name;
    });
    select.value = comparedPlan || "";
    const difference = make("div", null, panel, "choice-differences");
    const status = make("output", null, difference);
    status.setAttribute("aria-live", "polite");
    const changes = make("div", null, difference);
    let request = 0;
    async function compare() {
      const currentRequest = ++request;
      const peer = peers.find(c => c.name === comparedPlan);
      changes.replaceChildren();
      status.textContent = peer ? "Loading stage choices…" : "";
      if (!peer) return;
      try {
        // Only the chosen peer is decoded. The grid retains no peer timeline.
        const doc = await decodeCase(document.getElementById("case-" + variants.indexOf(peer)));
        if (signal.aborted || currentRequest !== request) return;
        const cases = doc.rows.filter(r => r.kind === "build_case").map(r => r.values);
        const match = doc.rows.filter(r => r.kind === "candidate").map(r => r.values).find(r =>
          describes(r, peer.settings) && cases.some(({index, ...build}) => index === r.case && same(build, peer.settings.build)));
        const worker = match?.workers.find(w => w.rank === chosenView.rank);
        const other = doc.views.find(v => v.rank === chosenView.rank && v.mode === chosenView.mode && v.id === worker?.main)?.data.alternatives?.map;
        if (!other || !same(grid.columns, other.columns) || grid.rows.length !== other.rows.length
          || grid.rows.some((r, i) => r.row !== other.rows[i].row || !same(r.covers || [], other.rows[i].covers || []))) {
          status.textContent = "These plans have different stage maps for this rank.";
          return;
        }
        const changed = [];
        let total = 0, count = 0;
        for (const [i, row] of grid.rows.entries()) {
          const directions = new Map();
          row.cells.forEach((cell, j) => {
            const peerCell = other.rows[i].cells[j];
            if (!Array.isArray(peerCell) && !Array.isArray(cell)) return;
            const old = peerCell?.fixed ? "fixed" : peerCell?.[0], current = cell?.fixed ? "fixed" : cell?.[0];
            if (old != null || current != null) total++;
            if (old === current) return;
            count++;
            const key = JSON.stringify([old, current]);
            if (!directions.has(key)) directions.set(key, {old, current, columns: []});
            directions.get(key).columns.push(grid.columns[j]);
          });
          for (const change of directions.values()) changed.push({stage: row.row, ...change});
        }
        status.textContent = count + " of " + total + " stage choices differ on rank " + chosenView.rank + ".";
        if (count) {
          const table = make("table", null, changes);
          const header = make("tr", null, table);
          ["Stage", "Microbatch", "Compared plan", "Selected plan"].forEach(name => make("th", name, header));
          for (const change of changed) {
            const tr = make("tr", null, table);
            [change.stage, span(change.columns, "", ""), human(change.old || "none"), human(change.current || "none")]
              .forEach(value => make("td", value, tr));
          }
        }
      } catch (error) {
        if (!signal.aborted && currentRequest === request) status.textContent = "Could not load stage choices. " + error.message;
      }
    }
    select.onchange = () => { comparedPlan = select.value || null; show("tasks"); compare(); };
    if (tab === "tasks" && comparedPlan) compare();
  }

  const diagram = make("div", null, make("div", null, panel, "scroll"), "stage-diagram");
  const table = make("table", null, diagram);
  const svg = tag => document.createElementNS("http://www.w3.org/2000/svg", tag);
  const overlay = svg("svg");
  overlay.classList.add("stage-routes");
  overlay.setAttribute("aria-hidden", "true");
  diagram.append(overlay);
  const marker = svg("marker");
  marker.id = "traversal-tip";
  for (const [key, value] of Object.entries({viewBox: "0 0 6 6", refX: 5.5, refY: 3,
    markerWidth: 5, markerHeight: 5, markerUnits: "userSpaceOnUse", orient: "auto"})) marker.setAttribute(key, value);
  const tip = svg("path"); tip.setAttribute("d", "M0 0 L6 3 L0 6 Z"); tip.setAttribute("fill", "currentColor");
  const defs = svg("defs"); marker.append(tip); defs.append(marker); overlay.append(defs);
  const paths = svg("g"); overlay.append(paths);
  let returns = [];

  drawReturns = () => {
    if (root.hidden) return;
    const bounds = diagram.getBoundingClientRect();
    if (!bounds.width || !bounds.height) return;
    // Use the swatches' measured edges. The table can reflow or scroll on its own.
    const rects = new Map();
    const box = tile => {
      if (!rects.has(tile)) {
        const b = tile.querySelector("a").getBoundingClientRect();
        rects.set(tile, {l: b.left - bounds.left, r: b.right - bounds.left,
          t: b.top - bounds.top, b: b.bottom - bounds.top,
          x: b.left - bounds.left + b.width / 2, y: b.top - bounds.top + b.height / 2});
      }
      return rects.get(tile);
    };
    const lines = document.createDocumentFragment();
    for (const edge of returns) {
      const a = box(edge.from), b = box(edge.to);
      const down = b.y > a.y, right = b.x > a.x;
      let points;
      if (edge.sameLine) {
        const gutter = edge.from.getBoundingClientRect().bottom - bounds.top;
        points = [[a.x, a.b + 1], [a.x, gutter], [b.x, gutter], [b.x, b.b + 1]];
      } else if (edge.rowWrap) {
        const start = down ? a.b + 1 : a.t - 1, end = down ? b.t - 1 : b.b + 1;
        const gutter = (start + end) / 2;
        points = [[a.x, start], [a.x, gutter], [b.x, gutter], [b.x, end]];
      } else {
        const source = edge.from.getBoundingClientRect();
        const gutter = (right ? source.right : source.left) - bounds.left;
        const start = right ? a.r + 1 : a.l - 1;
        if (edge.neighborColumn) {
          points = [[start, a.y], [gutter, a.y], [gutter, b.y], [right ? b.l - 1 : b.r + 1, b.y]];
        } else {
          // For a longer jump, cross columns in the gap beside the destination row.
          const target = edge.to.getBoundingClientRect();
          const across = (down ? target.top : target.bottom) - bounds.top;
          points = [[start, a.y], [gutter, a.y], [gutter, across], [b.x, across], [b.x, down ? b.t - 1 : b.b + 1]];
        }
      }
      const path = svg("path");
      path.classList.add("return-path");
      path.dataset.from = edge.start.join(","); path.dataset.to = edge.end.join(",");
      path.setAttribute("d", "M" + points.map(p => p.join(" ")).join(" L"));
      path.setAttribute("marker-end", "url(#traversal-tip)");
      lines.append(path);
    }
    paths.replaceChildren(lines);
  };
  const observer = new ResizeObserver(() => drawReturns());
  observer.observe(diagram);
  signal.addEventListener("abort", () => observer.disconnect(), {once: true});

  function drawGrid() {
    table.replaceChildren();
    const header = make("tr", null, table);
    for (const label of ["Stage", "Model location", ...grid.columns.map(c => "MB " + c), "Form"]) make("th", label, header);
    const lines = expanded ? grid.rows.map(row => [row]) : compact.map(group => group.members);
    const rowAt = new Map(), columnAt = new Map(grid.columns.map((c, i) => [c, i]));
    const tiles = [], visitsInOrder = [...(visits[phase]?.values() || [])];
    const stepAt = new Map(visitsInOrder.map((p, i) => [p.join(","), i]));
    for (const [i, members] of lines.entries()) {
      const stages = members.map(row => row.row), covers = members.flatMap(row => row.covers || []);
      for (const stage of stages) rowAt.set(stage, i);
      const tr = make("tr", null, table);
      const stageLabel = span(stages, "stage", "stages");
      make("td", stageLabel, tr);
      const modules = [...new Set(members.flatMap(row => row.modules || []))];
      make("td", stageLocation(covers, modules) || "—", tr).title = [...modules, parts(covers)].filter(Boolean).join("\n");
      const cells = members[0].cells.map((cell, j) => {
        const td = make("td", null, tr, "choice-cell");
        if (!cell) { make("span", "·", td, "none"); return null; }
        const column = grid.columns[j];
        const link = make("a", null, td);
        const ordinal = stepAt.get([column, stages[0]].join(","));
        const next = ordinal != null && visitsInOrder[ordinal + 1];
        const visit = members.length === 1 && ordinal != null ? "\n" + human(phase) + " " + (ordinal + 1) + " of " + visitsInOrder.length
          + (next ? " → stage " + next[1] + ", microbatch " + next[0] : "") : "";
        function destination(id, label) {
          link.href = "#" + id;
          link.title = stageLabel + " · microbatch " + column + " · " + label + visit;
          link.setAttribute("aria-label", link.title);
          link.onclick = event => {
            event.preventDefault();
            const target = document.getElementById(id);
            target.closest("details").open = true;
            target.scrollIntoView({behavior: "smooth", block: "center"});
          };
        }
        if (cell.fixed) {
          const index = cell.fixed.find(i => ALTERNATIVES.single[i].phase === phase) ?? cell.fixed[0];
          link.style.setProperty("--c", PALETTE.control);
          destination("single-" + index, fixedLabel(cell));
          return td;
        }
        const counts = new Map();
        for (const row of members) {
          const choice = row.cells[j][0];
          counts.set(choice, (counts.get(choice) || 0) + 1);
        }
        const fill = name => name == null ? "#bdbdbd" : optionColor(name);
        let selected = human(cell[0] || "no selection");
        if (counts.size === 1) {
          link.style.setProperty("--c", fill(cell[0]));
          if (members.length > 1) selected += " " + members.length + " of " + members.length + " (100%)";
        } else {
          const stops = [], labels = [];
          let at = 0;
          for (const name of [...options, null].filter(name => counts.has(name))) {
            const n = counts.get(name);
            stops.push(fill(name) + " " + (100 * at / members.length) + "% " + (100 * (at + n) / members.length) + "%");
            labels.push(human(name || "no selection") + " " + n + " of " + members.length
              + " (" + (100 * n / members.length).toLocaleString(undefined, {maximumFractionDigits: 1}) + "%)");
            at += n;
          }
          link.style.backgroundImage = "linear-gradient(to right, " + stops.join(", ") + ")";
          selected = labels.join(" · ");
        }
        destination("form-" + cell[1], selected + " · " + title(ALTERNATIVES.forms[cell[1]]));
        return td;
      });
      tiles.push(cells);
      const forms = new Set(members[0].cells.filter(Boolean).map(cell =>
        cell.fixed ? fixedLabel(cell) : kind(ALTERNATIVES.forms[cell[1]], stages)));
      make("td", [...forms].join(" / "), tr);
    }
    // Neighboring visits use short arrows. Each remaining visible transition gets a return path.
    const symbols = {right: "→", left: "←", down: "↓", up: "↑"};
    const seen = new Set();
    returns = [];
    const breadth = candidate?.ordering?.breadth ?? DATA.configuration?.ordering?.breadth;
    for (let n = 1; n < visitsInOrder.length; n++) {
      const [fromMB, fromStage] = visitsInOrder[n - 1], [toMB, toStage] = visitsInOrder[n];
      const i = rowAt.get(fromStage), j = columnAt.get(fromMB);
      const di = rowAt.get(toStage) - i, dj = columnAt.get(toMB) - j;
      const direction = fromStage === toStage && Math.abs(dj) === 1 ? (dj > 0 ? "right" : "left")
        : fromMB === toMB && Math.abs(di) === 1 ? (di > 0 ? "down" : "up") : null;
      const from = tiles[i]?.[j];
      const to = tiles[i + di]?.[j + dj];
      if (!from || !to || from === to) continue;
      if (direction) {
        if (!from.querySelector("." + direction)) {
          const arrow = make("span", symbols[direction], from, "traversal-arrow " + direction);
          arrow.setAttribute("aria-hidden", "true");
          arrow.dataset.from = visitsInOrder[n - 1].join(",");
          arrow.dataset.to = visitsInOrder[n].join(",");
        }
        continue;
      }
      const changesPass = breadth && Math.floor(j / breadth) !== Math.floor((j + dj) / breadth);
      if (!di && fromStage !== toStage && !changesPass) continue; // A repeated transition inside a collapsed span.
      const key = [i, j, di, dj].join(",");
      if (seen.has(key)) continue;
      seen.add(key);
      returns.push({from, to, start: visitsInOrder[n - 1], end: visitsInOrder[n],
        sameLine: di === 0, rowWrap: Math.abs(di) === 1 && !changesPass && dj !== 0, neighborColumn: Math.abs(dj) === 1});
    }
    drawReturns();
  }
  drawGrid();
}
