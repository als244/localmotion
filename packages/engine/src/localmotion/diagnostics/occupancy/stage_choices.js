// The task grid shares the stage and microbatch coordinates of the compute timeline.
if (ALTERNATIVES.map) {
  const grid = ALTERNATIVES.map;
  const panel = make("div", null, root, "panel map");
  const head = make("div", null, panel, "head");
  make("h2", "Stage choices", head);
  make("span", grid.rows.length + " stages · " + grid.columns.length + " microbatches", head, "meta");
  const legend = make("div", null, panel, "legend");
  for (const name of ALTERNATIVES.options) {
    make("span", human(name), legend).style.setProperty("--c", optionColor(name));
  }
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
    const key = JSON.stringify(row.cells), last = compact.at(-1);
    if (last?.key === key && row.row === last.rows.at(-1) + 1) {
      last.rows.push(row.row);
      last.covers.push(...(row.covers || []));
    } else compact.push({key, rows: [row.row], cells: row.cells, covers: [...(row.covers || [])]});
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
            const old = other.rows[i].cells[j]?.[0], current = cell?.[0];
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

  const table = make("table", null, make("div", null, panel, "scroll"));
  function drawGrid() {
    table.replaceChildren();
    const header = make("tr", null, table);
    for (const label of ["Stage", "Model location", ...grid.columns.map(c => "MB " + c), "Form"]) make("th", label, header);
    const lines = expanded ? grid.rows.map(r => ({rows: [r.row], cells: r.cells, covers: r.covers})) : compact;
    const rowAt = new Map(), columnAt = new Map(grid.columns.map((c, i) => [c, i]));
    const tiles = [], visitsInOrder = [...(visits[phase]?.values() || [])];
    const stepAt = new Map(visitsInOrder.map((p, i) => [p.join(","), i]));
    for (const [i, line] of lines.entries()) {
      for (const stage of line.rows) rowAt.set(stage, i);
      const tr = make("tr", null, table);
      const stages = span(line.rows, "stage", "stages");
      make("td", stages, tr);
      make("td", stageLocation(line.covers) || "—", tr).title = parts(line.covers);
      const cells = line.cells.map((cell, j) => {
        const td = make("td", null, tr, "choice-cell");
        if (!cell) { make("span", "·", td, "none"); return null; }
        const column = grid.columns[j];
        const link = make("a", null, td);
        link.href = "#form-" + cell[1];
        const label = stages + " · microbatch " + column + " · " + human(cell[0] || "no selection") + " · " + title(ALTERNATIVES.forms[cell[1]]);
        const ordinal = stepAt.get([column, line.rows[0]].join(","));
        const next = ordinal != null && visitsInOrder[ordinal + 1];
        link.title = label + (line.rows.length === 1 && ordinal != null ? "\n" + human(phase) + " " + (ordinal + 1) + " of " + visitsInOrder.length
          + (next ? " → stage " + next[1] + ", microbatch " + next[0] : "") : "");
        link.setAttribute("aria-label", link.title);
        link.style.setProperty("--c", cell[0] ? optionColor(cell[0]) : "#bdbdbd");
        link.onclick = event => { event.preventDefault(); detail.open = true; document.getElementById("form-" + cell[1]).scrollIntoView({behavior: "smooth", block: "start"}); };
        return td;
      });
      tiles.push(cells);
      const forms = [...new Set(line.cells.filter(Boolean).map(cell => cell[1]))];
      make("td", forms.map(index => kind(ALTERNATIVES.forms[index], line.rows)).join(" / "), tr);
    }
    // Only neighbors get arrows. A wrap or a jump is available on the individual tile.
    const symbols = {right: "→", left: "←", down: "↓", up: "↑"};
    for (let n = 1; n < visitsInOrder.length; n++) {
      const [fromMB, fromStage] = visitsInOrder[n - 1], [toMB, toStage] = visitsInOrder[n];
      const i = rowAt.get(fromStage), j = columnAt.get(fromMB);
      const di = rowAt.get(toStage) - i, dj = columnAt.get(toMB) - j;
      const direction = fromStage === toStage && Math.abs(dj) === 1 ? (dj > 0 ? "right" : "left")
        : fromMB === toMB && Math.abs(di) === 1 ? (di > 0 ? "down" : "up") : null;
      const from = tiles[i]?.[j];
      if (!direction || !from || !tiles[i + di]?.[j + dj] || from.querySelector("." + direction)) continue;
      make("span", symbols[direction], from, "traversal-arrow " + direction).setAttribute("aria-hidden", "true");
    }
  }
  drawGrid();
}
