'use strict';

(function () {
  const RING_MAX = 300;
  const POLL_MS = 100;

  const BUILTIN_PALETTE = [
    { group: 'Control', id: 'ReactiveFallback', type: 'Control', ports: [] },
    { group: 'Control', id: 'ReactiveSequence', type: 'Control', ports: [] },
    { group: 'Control', id: 'Sequence', type: 'Control', ports: [] },
    { group: 'Control', id: 'SequenceWithMemory', type: 'Control', ports: [] },
    { group: 'Control', id: 'Fallback', type: 'Control', ports: [] },
    { group: 'Control', id: 'Parallel', type: 'Control', ports: [
      { dir: 'input', name: 'success_count', type: 'int', def: '-1' },
      { dir: 'input', name: 'failure_count', type: 'int', def: '1' },
    ] },
    { group: 'Decorator', id: 'Inverter', type: 'Decorator', ports: [] },
    { group: 'Decorator', id: 'Timeout', type: 'Decorator', ports: [
      { dir: 'input', name: 'msec', type: 'unsigned', def: '1000' },
    ] },
    { group: 'Decorator', id: 'RetryUntilSuccessful', type: 'Decorator', ports: [
      { dir: 'input', name: 'num_attempts', type: 'int', def: '3' },
    ] },
    { group: 'Decorator', id: 'ForceSuccess', type: 'Decorator', ports: [] },
    { group: 'Decorator', id: 'ForceFailure', type: 'Decorator', ports: [] },
  ];

  const state = {
    tab: 'monitor',
    frozen: false,
    frames: [],
    viewIdx: -1,
    transitions: [],
    lastTransKey: null,
    selectedUid: null,
    prevObs: {},
    prevIntent: {},
    prevMem: {},
    mapRange: 2.0,
    monPanZoom: { tx: 20, ty: 20, scale: 1, fitted: false },
    edPanZoom: { tx: 20, ty: 20, scale: 1, fitted: false },
    monLayout: 'LR',
    edLayout: 'LR',
    monCollapsed: new Set(),
    edCollapsed: new Set(),
    monCollapseSeeded: false,
    sideTab: 'inspector',
    // Editor state
    trees: {},
    mainTreeId: 'SoccerMain',
    activeTreeId: 'SoccerMain',
    treeModels: [],
    draftModels: [],
    selectedPaletteId: 'ReactiveSequence',
    selectedEditId: null,
    nextEditId: 1,
    xmlPath: '',
    xmlDirty: false,
    genPorts: [
      { dir: 'input', type: 'double', name: 'range_m', def: '1.5' },
      { dir: 'output', type: 'double', name: 'dist_m', def: '' },
    ],
    genOutTab: 'hpp',
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

  function svgEl(tag, attrs, text) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== undefined && v !== null) el.setAttribute(k, String(v));
      }
    }
    if (text !== undefined) el.textContent = text;
    return el;
  }

  function fmtVal(v) {
    if (v === null || v === undefined) return 'null';
    if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(3);
    if (typeof v === 'boolean') return v ? 'true' : 'false';
    if (typeof v === 'object') return JSON.stringify(v);
    return String(v);
  }

  // -------------------------------------------------------------------------
  // Tabs
  // -------------------------------------------------------------------------
  document.querySelectorAll('.tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.tab = btn.dataset.tab;
      document.querySelectorAll('.tab').forEach((b) => b.classList.toggle('active', b === btn));
      document.querySelectorAll('.tabpanel').forEach((p) =>
        p.classList.toggle('active', p.id === 'tab-' + state.tab));
      if (state.tab === 'editor' && !Object.keys(state.trees).length) {
        loadXmlFromServer();
      }
    });
  });

  function activateSideTab(name) {
    state.sideTab = name;
    document.querySelectorAll('.side-tab').forEach((btn) => {
      const active = btn.dataset.sideTab === name;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    document.querySelectorAll('.side-pane').forEach((pane) =>
      pane.classList.toggle('active', pane.dataset.sidePane === name));
    if (name === 'inspector') $('inspectorNotice').classList.add('hidden');
  }

  document.querySelectorAll('.side-tab').forEach((btn) => {
    btn.addEventListener('click', () => activateSideTab(btn.dataset.sideTab));
  });

  // -------------------------------------------------------------------------
  // Pan / Zoom SVG helper
  // -------------------------------------------------------------------------
  function attachPanZoom(svg, pz, onRedraw) {
    let dragging = false;
    let startX = 0;
    let startY = 0;
    let origTx = 0;
    let origTy = 0;

    svg.addEventListener('pointerdown', (e) => {
      if (e.target.closest('.bt-node')) return;
      dragging = true;
      startX = e.clientX;
      startY = e.clientY;
      origTx = pz.tx;
      origTy = pz.ty;
      svg.classList.add('dragging');
      svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      pz.tx = origTx + (e.clientX - startX);
      pz.ty = origTy + (e.clientY - startY);
      applyPanZoom(svg, pz);
    });
    svg.addEventListener('pointerup', () => {
      dragging = false;
      svg.classList.remove('dragging');
    });
    svg.addEventListener('pointercancel', () => {
      dragging = false;
      svg.classList.remove('dragging');
    });
    svg.addEventListener('wheel', (e) => {
      e.preventDefault();
      const rect = svg.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      const nextScale = Math.max(0.25, Math.min(2.6, pz.scale * factor));
      const ratio = nextScale / pz.scale;
      pz.tx = mx - (mx - pz.tx) * ratio;
      pz.ty = my - (my - pz.ty) * ratio;
      pz.scale = nextScale;
      applyPanZoom(svg, pz);
    }, { passive: false });
    if (onRedraw) applyPanZoom(svg, pz);
  }

  function applyPanZoom(svg, pz) {
    const vp = svg.querySelector('g.viewport');
    if (vp) vp.setAttribute('transform', `translate(${pz.tx.toFixed(1)},${pz.ty.toFixed(1)}) scale(${pz.scale.toFixed(3)})`);
  }

  function fitTreeView(svg, pz, bounds) {
    if (!bounds || bounds.w <= 0 || bounds.h <= 0) return;
    const rect = svg.getBoundingClientRect();
    const vw = Math.max(200, rect.width || 640);
    const vh = Math.max(200, rect.height || 420);
    const pad = 28;
    const scale = Math.max(0.28, Math.min(1.25, Math.min((vw - pad * 2) / bounds.w, (vh - pad * 2) / bounds.h)));
    pz.scale = scale;
    pz.tx = (vw - bounds.w * scale) / 2 - bounds.minX * scale;
    pz.ty = pad - bounds.minY * scale;
    pz.fitted = true;
    applyPanZoom(svg, pz);
  }

  // -------------------------------------------------------------------------
  // Tidy LR/TD tree layout and shared SVG renderer
  // -------------------------------------------------------------------------
  const NODE_W = 190;
  const NODE_H = 50;
  const LR_GAP_X = 58;
  const LR_GAP_Y = 14;
  const TD_GAP_X = 24;
  const TD_GAP_Y = 48;

  function layoutTree(root, getChildren, direction = 'LR') {
    if (!root) return { items: [], edges: [], bounds: null, direction };
    const meta = new Map();
    const items = [];
    const edges = [];
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;

    const remember = (node, x, y, parentAnchor) => {
      const cx = x + NODE_W / 2;
      const cy = y + NODE_H / 2;
      items.push({ node, x, y, cx, cy });
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x + NODE_W);
      maxY = Math.max(maxY, y + NODE_H);
      if (parentAnchor) {
        const to = direction === 'LR' ? { x, y: cy } : { x: cx, y };
        edges.push({ from: parentAnchor, to, child: node });
      }
      return { cx, cy };
    };

    if (direction === 'LR') {
      function measure(node) {
        const kids = getChildren(node) || [];
        let span = NODE_H;
        if (kids.length) {
          span = kids.reduce((sum, child, idx) => sum + measure(child) + (idx ? LR_GAP_Y : 0), 0);
          span = Math.max(NODE_H, span);
        }
        meta.set(node, span);
        return span;
      }
      function place(node, depth, top, parentAnchor) {
        const span = meta.get(node);
        const x = depth * (NODE_W + LR_GAP_X);
        const y = top + (span - NODE_H) / 2;
        const pos = remember(node, x, y, parentAnchor);
        let childTop = top;
        for (const child of (getChildren(node) || [])) {
          const childSpan = meta.get(child);
          place(child, depth + 1, childTop, { x: x + NODE_W, y: pos.cy });
          childTop += childSpan + LR_GAP_Y;
        }
      }
      measure(root);
      place(root, 0, 0, null);
    } else {
      function measure(node) {
        const kids = getChildren(node) || [];
        let width = NODE_W;
        if (kids.length) {
          width = kids.reduce((sum, child, idx) => sum + measure(child) + (idx ? TD_GAP_X : 0), 0);
          width = Math.max(NODE_W, width);
        }
        meta.set(node, width);
        return width;
      }
      function place(node, left, depth, parentAnchor) {
        const width = meta.get(node);
        const x = left + (width - NODE_W) / 2;
        const y = depth * (NODE_H + TD_GAP_Y);
        const pos = remember(node, x, y, parentAnchor);
        let childLeft = x + NODE_W / 2 - (getChildren(node) || []).reduce(
          (sum, child, idx) => sum + meta.get(child) + (idx ? TD_GAP_X : 0), 0) / 2;
        for (const child of (getChildren(node) || [])) {
          const childWidth = meta.get(child);
          place(child, childLeft, depth + 1, { x: pos.cx, y: y + NODE_H });
          childLeft += childWidth + TD_GAP_X;
        }
      }
      measure(root);
      place(root, 0, 0, null);
    }

    return { items, edges, direction, bounds: { minX, minY, w: maxX - minX, h: maxY - minY } };
  }

  function edgePath(edge, direction) {
    if (direction === 'LR') {
      const midX = (edge.from.x + edge.to.x) / 2;
      return `M ${edge.from.x} ${edge.from.y} C ${midX} ${edge.from.y}, ${midX} ${edge.to.y}, ${edge.to.x} ${edge.to.y}`;
    }
    const midY = (edge.from.y + edge.to.y) / 2;
    return `M ${edge.from.x} ${edge.from.y} C ${edge.from.x} ${midY}, ${edge.to.x} ${midY}, ${edge.to.x} ${edge.to.y}`;
  }

  function addCollapseControl(group, direction, collapsed, onToggle) {
    const x = direction === 'LR' ? NODE_W : NODE_W / 2;
    const y = direction === 'LR' ? NODE_H / 2 : NODE_H;
    const hit = svgEl('g', { class: 'collapse-hit', transform: `translate(${x},${y})` });
    hit.appendChild(svgEl('circle', { class: 'collapse-dot', r: 9 }));
    hit.appendChild(svgEl('text', { class: 'collapse-sign', x: 0, y: 4, 'text-anchor': 'middle' }, collapsed ? '+' : '−'));
    hit.addEventListener('pointerdown', (ev) => {
      if (ev.button !== undefined && ev.button !== 0) return;
      ev.preventDefault();
      ev.stopPropagation();
      onToggle();
    });
    group.appendChild(hit);
  }

  function renderTreeSvg(svg, pz, layout, opts) {
    svg.innerHTML = '';
    const vp = svgEl('g', { class: 'viewport' });
    svg.appendChild(vp);
    if (!layout.items.length) return;

    for (const edge of layout.edges) {
      const statusCls = opts.isEditor ? '' : ` s-${edge.child.status || 'IDLE'}`;
      vp.appendChild(svgEl('path', { class: 'bt-edge' + statusCls, d: edgePath(edge, layout.direction) }));
    }

    for (const item of layout.items) {
      const node = item.node;
      const cat = opts.getCategory(node);
      const status = node.status || 'IDLE';
      const selected = opts.getId(node) === opts.selectedId;
      const unknown = opts.isUnknown && opts.isUnknown(node);
      const collapsed = Boolean(opts.isCollapsed && opts.isCollapsed(node));
      const canCollapse = Boolean(opts.canCollapse && opts.canCollapse(node));
      const group = svgEl('g', {
        class: `bt-node ty-${cat}${opts.isEditor ? '' : ' s-' + status}${selected ? ' selected' : ''}${unknown ? ' unknown' : ''}${collapsed ? ' collapsed' : ''}`,
        transform: `translate(${item.x},${item.y})`,
      });
      const regName = opts.getRegName(node);
      const instName = opts.getInstName(node);
      const primary = instName && instName !== regName ? instName : regName;
      const secondary = instName && instName !== regName ? regName : opts.getSubtitle(node);
      group.appendChild(svgEl('title', null, `${primary}${secondary ? ' — ' + secondary : ''}`));
      group.appendChild(svgEl('rect', { class: 'box', width: NODE_W, height: NODE_H, rx: 7, ry: 7 }));
      group.appendChild(svgEl('rect', { class: 'strip', x: 0, y: 0, width: 6, height: NODE_H, rx: 3, ry: 3 }));
      group.appendChild(svgEl('text', { class: 't1', x: 13, y: 20 }, String(primary || '?').slice(0, 24)));
      group.appendChild(svgEl('text', { class: 't2', x: 13, y: 38 }, String(secondary || '').slice(0, opts.isEditor ? 26 : 17)));
      const badge = cat.slice(0, 4).toUpperCase();
      group.appendChild(svgEl('rect', { class: 'tbr', x: NODE_W - 42, y: 5, width: 36, height: 14, rx: 4 }));
      group.appendChild(svgEl('text', { class: 'tb', x: NODE_W - 24, y: 15, 'text-anchor': 'middle' }, badge));
      if (!opts.isEditor) {
        group.appendChild(svgEl('rect', { class: 'status-bg', x: NODE_W - 62, y: 29, width: 56, height: 14, rx: 7 }));
        group.appendChild(svgEl('text', { class: 'status-text', x: NODE_W - 34, y: 39, 'text-anchor': 'middle' }, status));
      }
      if (canCollapse) addCollapseControl(group, layout.direction, collapsed, () => opts.onToggleCollapsed(node));
      group.addEventListener('pointerdown', (ev) => {
        if (ev.button !== undefined && ev.button !== 0) return;
        ev.stopPropagation();
        opts.onSelect(node);
      });
      if (canCollapse) {
        group.addEventListener('dblclick', (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          opts.onToggleCollapsed(node);
        });
      }
      vp.appendChild(group);
    }

    if (!pz.fitted) fitTreeView(svg, pz, layout.bounds);
    else applyPanZoom(svg, pz);
  }

  // -------------------------------------------------------------------------
  // Tab 1: Live Monitor rendering (in-place DOM updates so clicks never drop)
  // -------------------------------------------------------------------------
  let lastMonitorBounds = null;
  let monCacheKey = '';
  let monNodeDom = new Map();
  let monEdgeDom = [];
  let monLayout = null;
  let monSnap = null;

  function renderMonitorTree(snap) {
    monSnap = snap;
    const nodes = snap.nodes || [];
    const byUid = new Map(nodes.map((node) => [node.uid, node]));
    const root = byUid.get(snap.root_uid) || nodes[0];
    if (!root) return;

    if (!state.monCollapseSeeded) {
      for (const uid of (root.children_uids || [])) {
        const child = byUid.get(uid);
        if (child && (child.children_uids || []).length &&
            ['Control', 'Decorator', 'SubTree'].includes(child.type) && child.status !== 'RUNNING') {
          state.monCollapsed.add(child.uid);
        }
      }
      state.monCollapseSeeded = true;
    }

    const structureKey = nodes.map((node) => `${node.uid}:${(node.children_uids || []).join(',')}`).join(';');
    const collapseKey = [...state.monCollapsed].sort((a, b) => a - b).join(',');
    const cacheKey = `${snap.reload_count || 0}|${structureKey}|${state.monLayout}|${collapseKey}`;
    const visibleChildren = (node) => state.monCollapsed.has(node.uid) ? [] :
      (node.children_uids || []).map((uid) => byUid.get(uid)).filter(Boolean);

    if (cacheKey !== monCacheKey) {
      monCacheKey = cacheKey;
      monNodeDom = new Map();
      monEdgeDom = [];
      const svg = $('treeSvg');
      svg.innerHTML = '';
      const viewport = svgEl('g', { class: 'viewport' });
      svg.appendChild(viewport);
      const layout = layoutTree(root, visibleChildren, state.monLayout);
      monLayout = layout;
      lastMonitorBounds = layout.bounds;

      for (const edge of layout.edges) {
        const path = svgEl('path', { class: 'bt-edge', d: edgePath(edge, layout.direction) });
        viewport.appendChild(path);
        monEdgeDom.push({ path, childUid: edge.child.uid });
      }

      for (const item of layout.items) {
        const node = item.node;
        const cat = node.type || 'Action';
        const regName = node.registration_name || node.name || '?';
        const instName = node.name || '';
        const primary = instName && instName !== regName ? instName : regName;
        const portText = Object.entries(node.ports || {}).slice(0, 2).map(([key, val]) => `${key}=${val}`).join(' · ');
        const secondary = instName && instName !== regName ? regName : portText;
        const collapsed = state.monCollapsed.has(node.uid);
        const canCollapse = (node.children_uids || []).length > 0 && ['Control', 'Decorator', 'SubTree'].includes(cat);
        const group = svgEl('g', {
          class: `bt-node ty-${cat}${collapsed ? ' collapsed' : ''}`,
          transform: `translate(${item.x},${item.y})`,
        });
        group.appendChild(svgEl('title', null, `${primary}${secondary ? ' — ' + secondary : ''}`));
        group.appendChild(svgEl('rect', { class: 'box', width: NODE_W, height: NODE_H, rx: 7, ry: 7 }));
        group.appendChild(svgEl('rect', { class: 'strip', x: 0, y: 0, width: 6, height: NODE_H, rx: 3, ry: 3 }));
        group.appendChild(svgEl('text', { class: 't1', x: 13, y: 20 }, primary.slice(0, 24)));
        group.appendChild(svgEl('text', { class: 't2', x: 13, y: 38 }, (secondary || '').slice(0, 17)));
        const badge = cat.slice(0, 4).toUpperCase();
        group.appendChild(svgEl('rect', { class: 'tbr', x: NODE_W - 42, y: 5, width: 36, height: 14, rx: 4 }));
        group.appendChild(svgEl('text', { class: 'tb', x: NODE_W - 24, y: 15, 'text-anchor': 'middle' }, badge));
        group.appendChild(svgEl('rect', { class: 'status-bg', x: NODE_W - 62, y: 29, width: 56, height: 14, rx: 7 }));
        const statusText = svgEl('text', { class: 'status-text', x: NODE_W - 34, y: 39, 'text-anchor': 'middle' }, node.status || 'IDLE');
        group.appendChild(statusText);

        const toggleCollapsed = () => {
          if (state.monCollapsed.has(node.uid)) state.monCollapsed.delete(node.uid);
          else state.monCollapsed.add(node.uid);
          state.monPanZoom.fitted = false;
          monCacheKey = '';
          renderMonitorTree(monSnap);
        };
        if (canCollapse) addCollapseControl(group, layout.direction, collapsed, toggleCollapsed);
        group.addEventListener('pointerdown', (ev) => {
          if (ev.button !== undefined && ev.button !== 0) return;
          ev.stopPropagation();
          state.selectedUid = node.uid;
          activateSideTab('inspector');
          if (monSnap) renderMonitorTree(monSnap);
        });
        if (canCollapse) {
          group.addEventListener('dblclick', (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            toggleCollapsed();
          });
        }
        viewport.appendChild(group);
        monNodeDom.set(node.uid, { group, statusText });
      }

      if (!state.monPanZoom.fitted) fitTreeView(svg, state.monPanZoom, layout.bounds);
      else applyPanZoom(svg, state.monPanZoom);
    }

    for (const edge of monEdgeDom) {
      const child = byUid.get(edge.childUid);
      edge.path.setAttribute('class', `bt-edge s-${child ? child.status : 'IDLE'}`);
    }
    for (const [uid, dom] of monNodeDom.entries()) {
      const node = byUid.get(uid);
      if (!node) continue;
      const cat = node.type || 'Action';
      const status = node.status || 'IDLE';
      const selected = uid === state.selectedUid ? ' selected' : '';
      const collapsed = state.monCollapsed.has(uid) ? ' collapsed' : '';
      dom.group.setAttribute('class', `bt-node ty-${cat} s-${status}${selected}${collapsed}`);
      dom.statusText.textContent = status;
    }

    if ($('followActive').checked && monLayout) {
      const running = monLayout.items.find((item) => {
        const current = byUid.get(item.node.uid);
        return current && current.status === 'RUNNING' && !(current.children_uids || []).length;
      });
      if (running) {
        const rect = $('treeSvg').getBoundingClientRect();
        state.monPanZoom.tx = (rect.width || 600) / 2 - running.cx * state.monPanZoom.scale;
        state.monPanZoom.ty = (rect.height || 400) / 2 - running.cy * state.monPanZoom.scale;
        applyPanZoom($('treeSvg'), state.monPanZoom);
      }
    }

    const visibleCount = monLayout ? monLayout.items.length : nodes.length;
    const collapsedCount = state.monCollapsed.size;
    $('treeMeta').textContent = `${visibleCount}/${nodes.length} visible · ${collapsedCount} collapsed · reload #${snap.reload_count || 0}`;
    if (state.selectedUid !== null && byUid.has(state.selectedUid)) {
      renderInspector(byUid.get(state.selectedUid), snap, byUid);
    } else if (state.selectedUid === null && nodes.length) {
      const active = nodes.find((node) => node.name === snap.intent?.active_node) || root;
      if (active) renderInspector(active, snap, byUid);
    }
  }

  function resolveBlackboardKey(binding, snap) {
    if (typeof binding !== 'string' || !binding.startsWith('{') || !binding.endsWith('}')) return undefined;
    const key = binding.slice(1, -1);
    const obs = snap.obs || {};
    const mem = snap.memory || {};
    const intent = snap.intent || {};
    const map = {
      now: obs.now,
      estop: obs.estop,
      robot_mode: obs.robot_mode,
      nav_mode: obs.nav_mode,
      walk_kick: obs.walk_kick,
      walk_kicks: obs.walk_kicks,
      chosen_foot: mem.chosen_foot,
      out_vx: intent.vx,
      out_wz: intent.wz,
      out_track_ball: intent.head_track_ball,
      out_head_yaw: intent.head_yaw_offset_rad,
      out_has_head_yaw: intent.head_yaw_offset_rad !== null && intent.head_yaw_offset_rad !== undefined,
      out_kick_foot: intent.kick_foot,
      high_level: intent.high_level_state,
      active_node: intent.active_node,
    };
    return map[key];
  }

  function explainNodeEval(node, snap) {
    const obs = snap.obs || {};
    const mem = snap.memory || {};
    const cfg = snap.cfg || {};
    const reg = node.registration_name || node.name;
    const bxy = obs.ball_base_xy;
    const dist = bxy ? Math.hypot(bxy.x, bxy.y) : null;
    const bearing = bxy ? Math.atan2(bxy.y, bxy.x) : null;

    if (reg === 'IsBodyNotControllable') {
      return `estop=${obs.estop}, robot_mode="${obs.robot_mode}" (need stand|walk|kick)`;
    }
    if (reg === 'IsNavHold') {
      return `nav_mode="${obs.nav_mode}" (triggers when "hold")`;
    }
    if (reg === 'IsKickInFlightOrCooldown') {
      return `robot_mode="${obs.robot_mode}", walk_kick="${obs.walk_kick || ''}", kick_sent_at=${fmtVal(mem.kick_sent_at)}, cooldown=${fmtVal(mem.cooldown_until)}`;
    }
    if (reg === 'CanAttemptKick') {
      if (!bxy) return `ball_state="${obs.ball_state}", no ball_base_xy`;
      return `dist=${dist.toFixed(2)}m (enter<=${cfg.kick_enter_m}, exit<=${cfg.kick_exit_m}), std=${fmtVal(obs.ball_pos_std)}, speed=${fmtVal(obs.ball_speed)}`;
    }
    if (reg === 'InKickWindow') {
      if (!bxy) return 'no ball_base_xy';
      const fy = mem.chosen_foot === 'left_foot' ? (cfg.left_foot_y ?? -0.15) : (cfg.right_foot_y ?? 0.16);
      const ex = bxy.x - (cfg.kick_target_x ?? 0.19);
      const ey = bxy.y - fy;
      return `foot=${mem.chosen_foot || '?'} ex=${ex.toFixed(3)}m (<=±${cfg.kick_window_x}), ey=${ey.toFixed(3)}m (<=±${cfg.kick_window_y})`;
    }
    if (reg === 'StandingSettled') {
      return `standing=${obs.standing}, standing_since=${fmtVal(mem.standing_since)}`;
    }
    if (reg === 'HoldZeroForSettle') {
      return `holding vx=0, wz=0 waiting for standing=true (${obs.standing}) + settle >= ${cfg.kick_settle_s ?? 0.3}s`;
    }
    if (reg === 'FootBearingOK') {
      if (!bxy) return 'no ball_base_xy';
      const fy = mem.chosen_foot === 'left_foot' ? (cfg.left_foot_y ?? -0.15) : (cfg.right_foot_y ?? 0.16);
      const want = Math.asin(Math.max(-1, Math.min(1, fy / Math.max(dist, 1e-6))));
      const fb = Math.abs(Math.atan2(Math.sin(bearing - want), Math.cos(bearing - want)));
      const enterB = cfg.kick_bearing_enter_rad ?? 0.12;
      const exitB = cfg.kick_bearing_exit_rad ?? 0.24;
      const latched = !!(mem.hysteresis && mem.hysteresis.foot_bearing);
      return `|bearing_err|=${fb.toFixed(3)}rad (enter<=${enterB}, exit<=${exitB}, latched=${latched})`;
    }
    if (reg === 'CanDribble') {
      if (!bxy) return `ball_state="${obs.ball_state}", no ball_base_xy`;
      return `dist=${dist.toFixed(2)}m (enter<=${cfg.dribble_enter_m}, exit<=${cfg.dribble_exit_m}), std=${fmtVal(obs.ball_pos_std)}`;
    }
    if (reg === 'HasBallTrack') {
      if (!bxy) return `ball_state="${obs.ball_state}", no ball_base_xy`;
      return `ball_state="${obs.ball_state}", dist=${dist.toFixed(2)}m, bearing=${(bearing * 57.3).toFixed(1)}deg`;
    }
    return `${node.type || 'Node'} · status=${node.status}`;
  }

  function renderInspector(node, snap, byUid) {
    const stChip = $('inspStatus');
    if (!node) {
      stChip.className = 'chip off';
      stChip.textContent = '—';
      $('inspector').innerHTML = '<span class="muted">Click any node in the tree.</span>';
      return;
    }
    const st = node.status || 'IDLE';
    stChip.className = 'chip ' + (st === 'SUCCESS' ? 'ok' : (st === 'FAILURE' ? 'bad' : 'off'));
    stChip.textContent = st;

    const nav = [];
    if (byUid && node.parent_uid >= 0 && byUid.has(node.parent_uid)) {
      const p = byUid.get(node.parent_uid);
      nav.push(`<button data-jump="${p.uid}">↑ ${esc(p.name || p.registration_name)}</button>`);
    }
    if (byUid && node.children_uids && node.children_uids.length) {
      for (const cid of node.children_uids.slice(0, 6)) {
        const c = byUid.get(cid);
        if (c) nav.push(`<button data-jump="${c.uid}">↓ ${esc(c.name || c.registration_name)}</button>`);
      }
    }

    const evalText = snap ? explainNodeEval(node, snap) : '';
    const rows = [
      ['name', node.name],
      ['registration', node.registration_name],
      ['type / uid', `${node.type} (#${node.uid})`],
    ];
    if (node.ports) {
      for (const [k, v] of Object.entries(node.ports)) {
        const live = snap ? resolveBlackboardKey(v, snap) : undefined;
        rows.push([`port:${k}`, live !== undefined ? `${v} -> ${fmtVal(live)}` : v]);
      }
    }
    $('inspector').innerHTML =
      (nav.length ? `<div class="insp-nav">${nav.join('')}</div>` : '') +
      (evalText ? `<div class="insp-eval s-${st}">${esc(evalText)}</div>` : '') +
      '<table class="kv">' + rows.map(([k, v]) =>
        `<tr><td title="${esc(k)}">${esc(k)}</td><td title="${esc(fmtVal(v))}">${esc(fmtVal(v))}</td></tr>`).join('') + '</table>';

    $('inspector').querySelectorAll('button[data-jump]').forEach((b) => {
      b.addEventListener('click', () => {
        state.selectedUid = parseInt(b.dataset.jump, 10);
        activateSideTab('inspector');
        if (monSnap) renderMonitorTree(monSnap);
      });
    });
  }

  function renderMiniMap(snap) {
    const svg = $('miniMap');
    svg.innerHTML = '';
    const obs = snap.obs || {};
    const mem = snap.memory || {};
    const intent = snap.intent || {};
    const cfg = snap.cfg || {};

    const W = 400;
    const H = 300;
    const range = state.mapRange;
    const scale = (H * 0.78) / range;
    const ox = W / 2;
    const oy = H * 0.78;
    const toSvg = (x, y) => [ox - y * scale, oy - x * scale];

    // Grid
    const step = range <= 1.0 ? 0.2 : (range <= 2.5 ? 0.5 : 1.0);
    for (let g = -Math.ceil(range); g <= Math.ceil(range); g += step) {
      const [gx] = toSvg(0, g);
      svg.appendChild(svgEl('line', { class: 'mm-grid', x1: gx, y1: 0, x2: gx, y2: H }));
      const [, gy] = toSvg(g, 0);
      svg.appendChild(svgEl('line', { class: 'mm-grid', x1: 0, y1: gy, x2: W, y2: gy }));
    }
    svg.appendChild(svgEl('line', { class: 'mm-axis', x1: ox, y1: 0, x2: ox, y2: H }));
    svg.appendChild(svgEl('line', { class: 'mm-axis', x1: 0, y1: oy, x2: W, y2: oy }));
    svg.appendChild(svgEl('text', { class: 'mm-txt', x: ox + 4, y: 12 }, `+X (${range}m)`));

    // Engagement rings centered on robot origin
    const drawCircle = (cls, x, y, r) => {
      if (!r || r <= 0) return;
      const [sx, sy] = toSvg(x, y);
      svg.appendChild(svgEl('circle', { class: cls, cx: sx, cy: sy, r: r * scale }));
    };
    drawCircle('mm-drb-out', 0, 0, cfg.dribble_exit_m);
    drawCircle('mm-drb-in', 0, 0, cfg.dribble_enter_m);
    drawCircle('mm-kick-out', 0, 0, cfg.kick_exit_m);
    drawCircle('mm-kick-in', 0, 0, cfg.kick_enter_m);

    // Kick windows around left/right feet
    const tx = cfg.kick_target_x || 0.19;
    const wx = cfg.kick_window_x || 0.04;
    const wy = cfg.kick_window_y || 0.035;
    const drawWin = (footName, fy) => {
      const [x1, y1] = toSvg(tx + wx, fy + wy);
      const [x2, y2] = toSvg(tx - wx, fy - wy);
      const chosen = mem.chosen_foot === footName;
      const hit = mem.hysteresis && mem.hysteresis.kick_window && chosen;
      svg.appendChild(svgEl('rect', {
        class: 'mm-win' + (chosen ? ' chosen' : '') + (hit ? ' hit' : ''),
        x: Math.min(x1, x2),
        y: Math.min(y1, y2),
        width: Math.abs(x2 - x1),
        height: Math.abs(y2 - y1),
      }));
    };
    drawWin('left_foot', cfg.left_foot_y ?? -0.15);
    drawWin('right_foot', cfg.right_foot_y ?? 0.16);

    // Robot footprint + feet markers
    const [rx, ry] = toSvg(0, 0);
    svg.appendChild(svgEl('rect', {
      class: 'mm-robot',
      x: rx - 14, y: ry - 10, width: 28, height: 20, rx: 4,
    }));
    svg.appendChild(svgEl('polygon', {
      class: 'mm-robot',
      points: `${rx},${ry - 17} ${rx - 6},${ry - 9} ${rx + 6},${ry - 9}`,
    }));
    for (const fy of [cfg.left_foot_y ?? -0.15, cfg.right_foot_y ?? 0.16]) {
      const [fx, fyy] = toSvg(0.03, fy);
      svg.appendChild(svgEl('rect', { class: 'mm-foot', x: fx - 4, y: fyy - 6, width: 8, height: 12, rx: 2 }));
    }

    // Goal arrow
    if (obs.goal_base_xy) {
      const [gx, gy] = toSvg(obs.goal_base_xy.x, obs.goal_base_xy.y);
      svg.appendChild(svgEl('line', { class: 'mm-goal', x1: ox, y1: oy, x2: gx, y2: gy }));
      svg.appendChild(svgEl('circle', { class: 'mm-goal', cx: gx, cy: gy, r: 5 }));
    }

    // Velocity command vector
    const vx = intent.vx || 0;
    const wz = intent.wz || 0;
    if (Math.abs(vx) > 1e-4 || Math.abs(wz) > 1e-4) {
      const [vxEnd, vyEnd] = toSvg(vx * 1.5, wz * 0.6);
      svg.appendChild(svgEl('line', { class: 'mm-vel', x1: ox, y1: oy, x2: vxEnd, y2: vyEnd }));
    }

    // Head yaw scan indicator
    if (intent.head_yaw_offset_rad !== null && intent.head_yaw_offset_rad !== undefined) {
      const a = intent.head_yaw_offset_rad;
      const [hx, hy] = toSvg(0.65 * Math.cos(a), 0.65 * Math.sin(a));
      svg.appendChild(svgEl('line', { class: 'mm-head', x1: ox, y1: oy, x2: hx, y2: hy }));
    }

    // Ball + uncertainty circle
    if (obs.ball_base_xy) {
      const bx = obs.ball_base_xy.x;
      const by = obs.ball_base_xy.y;
      const [sx, sy] = toSvg(bx, by);
      if (obs.ball_pos_std && obs.ball_pos_std > 0) {
        svg.appendChild(svgEl('circle', { class: 'mm-std', cx: sx, cy: sy, r: obs.ball_pos_std * scale }));
      }
      const fill = obs.ball_state === 'tracking' ? '#f97316' : '#fbbf24';
      svg.appendChild(svgEl('circle', { class: 'mm-ball', cx: sx, cy: sy, r: Math.max(5, 0.1 * scale), fill }));
      svg.appendChild(svgEl('text', { class: 'mm-txt', x: sx + 8, y: sy + 3 },
        `(${bx.toFixed(2)}, ${by.toFixed(2)})`));
    }

    const dist = obs.ball_base_xy ? Math.hypot(obs.ball_base_xy.x, obs.ball_base_xy.y).toFixed(2) + 'm' : 'lost';
    $('mapLegend').textContent =
      `ball=${dist} · foot=${mem.chosen_foot || '—'} · vx=${vx.toFixed(2)} · wz=${wz.toFixed(2)}`;
  }

  function renderKvTable(tbl, obj, prevObj) {
    const keys = Object.keys(obj || {});
    tbl.innerHTML = keys.map((k) => {
      const val = fmtVal(obj[k]);
      const chg = prevObj && prevObj[k] !== undefined && fmtVal(prevObj[k]) !== val ? ' class="chg"' : '';
      return `<tr><td title="${esc(k)}">${esc(k)}</td><td${chg} title="${esc(val)}">${esc(val)}</td></tr>`;
    }).join('');
  }

  function renderHeartbeats(snap) {
    const ages = snap.ages || {};
    const obs = snap.obs || {};
    const chips = [];
    const addAge = (label, age, timeout) => {
      if (age === null || age === undefined) {
        chips.push(`<span class="chip off">${label}: none</span>`);
      } else if (timeout && age > timeout) {
        chips.push(`<span class="chip bad">${label}: ${age.toFixed(2)}s (stale)</span>`);
      } else {
        chips.push(`<span class="chip ok">${label}: ${age.toFixed(2)}s</span>`);
      }
    };
    addAge('mode', ages.mode_age_s, ages.mode_timeout_s);
    addAge('walk', ages.walk_age_s, ages.walk_timeout_s);
    addAge('ball', ages.ball_age_s, ages.ball_timeout_s);
    chips.push(obs.estop
      ? '<span class="chip bad">ESTOP: TRUE</span>'
      : (ages.estop_received ? '<span class="chip ok">estop: false</span>' : '<span class="chip off">estop: unreceived</span>'));
    $('heartbeats').innerHTML = chips.join('');
  }

  function renderSparkline(cursorIdx) {
    const vals = state.frames.map((f) => f.tick_us).filter((v) => typeof v === 'number' && Number.isFinite(v));
    if (!vals.length) return;
    const cur = state.frames[cursorIdx]?.tick_us;
    const sorted = [...vals].sort((a, b) => a - b);
    const p50 = sorted[Math.floor(sorted.length * 0.5)];
    const p99 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.99))];
    const mx = sorted[sorted.length - 1];

    $('tuCur').textContent = cur !== undefined ? cur.toFixed(1) : '—';
    $('tuP50').textContent = p50.toFixed(1);
    $('tuP99').textContent = p99.toFixed(1);
    $('tuMax').textContent = mx.toFixed(1);

    const svg = $('sparkline');
    svg.innerHTML = '';
    const W = 600;
    const H = 120;
    const top = Math.max(mx * 1.15, 10);
    const xOf = (i) => (state.frames.length <= 1 ? W : (i / (state.frames.length - 1)) * W);
    const yOf = (v) => H - (Math.max(0, v) / top) * (H - 12) - 4;

    const pts = state.frames.map((f, i) => `${xOf(i).toFixed(1)},${yOf(f.tick_us || 0).toFixed(1)}`);
    svg.appendChild(svgEl('polygon', {
      class: 'sp-area',
      points: `0,${H} ${pts.join(' ')} ${xOf(state.frames.length - 1).toFixed(1)},${H}`,
    }));
    svg.appendChild(svgEl('polyline', { class: 'sp-line', points: pts.join(' ') }));
    svg.appendChild(svgEl('line', { class: 'sp-p50', x1: 0, y1: yOf(p50), x2: W, y2: yOf(p50) }));
    svg.appendChild(svgEl('line', { class: 'sp-p99', x1: 0, y1: yOf(p99), x2: W, y2: yOf(p99) }));
    if (cursorIdx >= 0 && cursorIdx < state.frames.length) {
      const cx = xOf(cursorIdx);
      svg.appendChild(svgEl('line', { class: 'sp-cursor', x1: cx, y1: 0, x2: cx, y2: H }));
    }
  }

  function renderTransitionLog() {
    const ol = $('transitionLog');
    ol.innerHTML = '';
    for (const tr of state.transitions.slice(-40).reverse()) {
      const idx = state.frames.indexOf(tr.frameRef);
      const li = document.createElement('li');
      if (idx < 0) li.className = 'gone';
      li.innerHTML = `<span class="t">${tr.t.toFixed(2)}s</span><span class="hl">${esc(tr.hl)}</span><span class="an">${esc(tr.an)}</span>`;
      if (idx >= 0) {
        li.addEventListener('click', () => {
          setFrozen(true);
          state.viewIdx = idx;
          renderFrameAt(idx);
        });
      }
      ol.appendChild(li);
    }
  }

  function renderFrameAt(idx) {
    const snap = state.frames[idx];
    if (!snap) return;
    $('scrubber').max = Math.max(0, state.frames.length - 1);
    $('scrubber').value = idx;
    $('frameLabel').textContent = `frame ${idx + 1}/${state.frames.length}${state.frozen ? ' (FROZEN)' : ''}`;

    const intent = snap.intent || {};
    $('hlBadge').textContent = intent.high_level_state || '—';
    $('activeBadge').textContent = intent.active_node || '—';

    renderMonitorTree(snap);
    renderMiniMap(snap);
    renderHeartbeats(snap);
    renderPubPanel(snap);
    renderKvTable($('intentKv'), snap.intent, state.prevIntent);
    renderKvTable($('obsKv'), snap.obs, state.prevObs);
    renderKvTable($('memKv'), snap.memory, state.prevMem);
    state.prevIntent = { ...(snap.intent || {}) };
    state.prevObs = { ...(snap.obs || {}) };
    state.prevMem = { ...(snap.memory || {}) };
    renderSparkline(idx);
  }

  function renderPubPanel(snap) {
    const topics = snap.topics || {};
    const pub = topics.pub || {};
    const intent = snap.intent || {};
    const rows = [
      [pub.cmd_vel || '/task_bt/cmd_vel', `vx=${(intent.vx || 0).toFixed(2)}, wz=${(intent.wz || 0).toFixed(2)}`],
      [pub.head_yaw || '/task_bt/head_yaw_rad', intent.head_yaw_offset_rad !== null && intent.head_yaw_offset_rad !== undefined
        ? `${intent.head_yaw_offset_rad.toFixed(2)} rad` : (intent.head_track_ball ? 'tracking ball' : 'idle')],
      [pub.mode_request || '/mode_manager/request', pub.publish_mode_requests
        ? (intent.kick_foot || 'idle') : `gated (shadow; kick=${intent.kick_foot || '—'})`],
      [pub.state || '/task_bt/state', `${intent.high_level_state || '—'} · ${intent.active_node || '—'}`],
      [pub.tree_snapshot || '/task_bt/tree_snapshot', `${snap.node_count || 0} nodes @ ${(snap.tick_us || 0).toFixed(0)} us`],
    ];
    $('pubTopics').innerHTML = rows.map(([t, v]) =>
      `<div class="pub-row"><span class="pt">${esc(t)}</span><span class="pv">${esc(v)}</span></div>`).join('');

    const badge = $('overrideBadge');
    if (topics.test_override_active) {
      badge.className = 'chip ok';
      badge.textContent = 'override active';
    } else if (topics.allow_test_override) {
      badge.className = 'chip off';
      badge.textContent = 'sandbox ready';
    } else {
      badge.className = 'chip off';
      badge.textContent = 'sim live bus';
    }
  }

  const CLI_SNIPPETS = {
    estop_on: 'ros2 topic pub --once --qos-durability transient_local /safety/estop std_msgs/msg/Bool "{data: true}"',
    estop_off: 'ros2 topic pub --once --qos-durability transient_local /safety/estop std_msgs/msg/Bool "{data: false}"',
    falling: 'ros2 topic pub --once --qos-durability transient_local /mode_manager/state std_msgs/msg/String \'{data: "{\\"mode\\":\\"falling\\",\\"nav\\":\\"navigate\\"}"}\'',
    chase: 'ros2 topic pub -r 5 /ball_chase/status std_msgs/msg/String \'{data: "{\\"world_model\\":{\\"status\\":\\"tracking\\",\\"frame_id\\":\\"odom\\",\\"position\\":[1.5,0.0],\\"velocity\\":[0.0,0.0],\\"position_std_m\\":0.03}}"}\'',
    dribble: 'ros2 topic pub -r 5 /ball_chase/status std_msgs/msg/String \'{data: "{\\"world_model\\":{\\"status\\":\\"tracking\\",\\"frame_id\\":\\"odom\\",\\"position\\":[0.6,0.05],\\"velocity\\":[0.0,0.0],\\"position_std_m\\":0.03}}"}\'',
  };

  async function sendTestOverride(payload) {
    try {
      const res = await fetch('/api/test/override', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      $('pubMsg').textContent = data.message || '';
    } catch (err) {
      $('pubMsg').textContent = `override failed: ${err.message}`;
    }
  }

  $('pubPresets').querySelectorAll('button[data-preset]').forEach((b) => {
    b.addEventListener('click', () => {
      const p = b.dataset.preset;
      const presets = {
        search: { active: true, robot_mode: 'stand', nav_mode: 'navigate', ball_state: 'lost', standing: true },
        chase: { active: true, robot_mode: 'walk', nav_mode: 'navigate', ball_state: 'tracking', ball_x: 1.5, ball_y: 0.1, ball_pos_std: 0.03, standing: false },
        dribble: { active: true, robot_mode: 'walk', nav_mode: 'navigate', ball_state: 'tracking', ball_x: 0.60, ball_y: 0.05, ball_pos_std: 0.03, standing: false },
        kick: { active: true, robot_mode: 'stand', nav_mode: 'navigate', ball_state: 'tracking', ball_x: 0.19, ball_y: -0.15, ball_pos_std: 0.02, standing: true },
        kicking: { active: true, robot_mode: 'kick', nav_mode: 'navigate', ball_state: 'lost', walk_kick: 'kicking', standing: false },
        fall: { active: true, robot_mode: 'falling', nav_mode: 'navigate', ball_state: 'tracking', ball_x: 0.8, ball_y: 0.0 },
        estop: { active: true, estop: true, robot_mode: 'stand', nav_mode: 'navigate', ball_state: 'tracking', ball_x: 0.8, ball_y: 0.0 },
        hold: { active: true, robot_mode: 'stand', nav_mode: 'hold', ball_state: 'tracking', ball_x: 0.8, ball_y: 0.0 },
        clear: { active: false },
      };
      sendTestOverride(presets[p] || { active: false });
    });
  });

  $('pubCustomBtn').addEventListener('click', () => {
    const bx = parseFloat($('pubBx').value);
    const by = parseFloat($('pubBy').value);
    sendTestOverride({
      active: true,
      robot_mode: 'stand',
      nav_mode: 'navigate',
      ball_state: 'tracking',
      ball_x: Number.isFinite(bx) ? bx : 0.6,
      ball_y: Number.isFinite(by) ? by : 0.0,
      ball_pos_std: 0.03,
      standing: $('pubStand').checked,
    });
  });

  function updatePubCli() {
    $('pubCliText').textContent = CLI_SNIPPETS[$('pubCliSelect').value] || '';
  }
  $('pubCliSelect').addEventListener('change', updatePubCli);
  $('copyPubCli').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('pubCliText').textContent);
      $('pubMsg').textContent = 'CLI command copied.';
    } catch (_e) {
      $('pubMsg').textContent = 'Clipboard unavailable.';
    }
  });

  function setFrozen(on) {
    state.frozen = on;
    $('freezeBtn').textContent = on ? '▶ Resume' : '❚❚ Freeze';
    $('freezeBtn').classList.toggle('on', on);
  }

  // Controls
  $('followActive').addEventListener('change', () => renderFrameAt(state.viewIdx));
  $('zoomIn').addEventListener('click', () => {
    state.monPanZoom.scale = Math.min(2.6, state.monPanZoom.scale * 1.18);
    applyPanZoom($('treeSvg'), state.monPanZoom);
  });
  $('zoomOut').addEventListener('click', () => {
    state.monPanZoom.scale = Math.max(0.25, state.monPanZoom.scale * 0.84);
    applyPanZoom($('treeSvg'), state.monPanZoom);
  });
  $('fitView').addEventListener('click', () => fitTreeView($('treeSvg'), state.monPanZoom, lastMonitorBounds));
  $('monLayoutToggle').querySelectorAll('button').forEach((button) => {
    button.addEventListener('click', () => {
      state.monLayout = button.dataset.layout;
      $('monLayoutToggle').querySelectorAll('button').forEach((item) => item.classList.toggle('on', item === button));
      state.monPanZoom.fitted = false;
      monCacheKey = '';
      if (monSnap) renderMonitorTree(monSnap);
    });
  });
  $('edLayoutToggle').querySelectorAll('button').forEach((button) => {
    button.addEventListener('click', () => {
      state.edLayout = button.dataset.layout;
      $('edLayoutToggle').querySelectorAll('button').forEach((item) => item.classList.toggle('on', item === button));
      state.edPanZoom.fitted = false;
      if (Object.keys(state.trees).length) renderBuilder();
    });
  });
  $('toggleTelemetry').addEventListener('click', () => {
    const collapsed = $('telemetryDock').classList.toggle('collapsed');
    document.querySelector('.monitor-main').classList.toggle('telemetry-collapsed', collapsed);
    $('toggleTelemetry').textContent = collapsed ? '⌃' : '⌄';
    $('toggleTelemetry').setAttribute('aria-expanded', collapsed ? 'false' : 'true');
  });
  $('mapRange').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      state.mapRange = parseFloat(b.dataset.range);
      $('mapRange').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
      if (state.frames[state.viewIdx]) renderMiniMap(state.frames[state.viewIdx]);
    });
  });
  $('freezeBtn').addEventListener('click', () => {
    setFrozen(!state.frozen);
    if (!state.frozen && state.frames.length) {
      state.viewIdx = state.frames.length - 1;
      renderFrameAt(state.viewIdx);
    } else {
      renderFrameAt(state.viewIdx);
    }
  });
  $('prevBtn').addEventListener('click', () => {
    if (!state.frames.length) return;
    setFrozen(true);
    state.viewIdx = Math.max(0, state.viewIdx - 1);
    renderFrameAt(state.viewIdx);
  });
  $('nextBtn').addEventListener('click', () => {
    if (!state.frames.length) return;
    setFrozen(true);
    state.viewIdx = Math.min(state.frames.length - 1, state.viewIdx + 1);
    renderFrameAt(state.viewIdx);
  });
  $('scrubber').addEventListener('input', (e) => {
    setFrozen(true);
    state.viewIdx = parseInt(e.target.value, 10);
    renderFrameAt(state.viewIdx);
  });
  $('clearBufBtn').addEventListener('click', () => {
    state.frames = [];
    state.transitions = [];
    state.viewIdx = -1;
    $('scrubber').max = 0;
    $('scrubber').value = 0;
    $('transitionLog').innerHTML = '';
    $('frameLabel').textContent = '0 frames';
  });

  document.addEventListener('keydown', (e) => {
    if (state.tab !== 'monitor') return;
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement.tagName)) return;
    if (e.code === 'Space') {
      e.preventDefault();
      $('freezeBtn').click();
    } else if (e.code === 'ArrowLeft') {
      $('prevBtn').click();
    } else if (e.code === 'ArrowRight') {
      $('nextBtn').click();
    }
  });

  // -------------------------------------------------------------------------
  // Polling /api/snapshot
  // -------------------------------------------------------------------------
  async function pollSnapshot() {
    try {
      const res = await fetch('/api/snapshot');
      const data = await res.json();
      const badge = $('connBadge');
      if (data.connected && data.snapshot) {
        badge.textContent = 'live';
        badge.className = 'badge ok';
      } else if (data.state_connected && data.state) {
        badge.textContent = 'state only';
        badge.className = 'badge warn';
      } else {
        badge.textContent = 'offline';
        badge.className = 'badge bad';
      }

      if (data.snapshot) {
        const snap = data.snapshot;
        if (snap.nodes_model_xml && !state.treeModels.length) {
          parseModelsFromXml(snap.nodes_model_xml);
          renderPalette();
        }
        const prev = state.frames[state.frames.length - 1];
        const sameStamp = prev && prev.stamp === snap.stamp && prev.tick_us === snap.tick_us;
        if (!sameStamp) {
          state.frames.push(snap);
          if (state.frames.length > RING_MAX) state.frames.shift();
          const hl = snap.intent?.high_level_state || '?';
          const an = snap.intent?.active_node || '?';
          const key = `${hl}|${an}`;
          if (key !== state.lastTransKey) {
            state.lastTransKey = key;
            state.transitions.push({ t: snap.obs?.now || 0, hl, an, frameRef: snap });
            if (state.transitions.length > 100) state.transitions.shift();
            renderTransitionLog();
          }
        }
        if (!state.frozen && state.frames.length) {
          state.viewIdx = state.frames.length - 1;
          renderFrameAt(state.viewIdx);
        }
      } else if (data.state) {
        $('hlBadge').textContent = data.state.high_level_state || '—';
        $('activeBadge').textContent = data.state.active_node || '—';
      }
    } catch (_err) {
      $('connBadge').textContent = 'disconnected';
      $('connBadge').className = 'badge bad';
    }
  }

  // -------------------------------------------------------------------------
  // Tab 2: Visual Editor & XML Builder
  // -------------------------------------------------------------------------
  function showBanner(cls, msg) {
    const b = $('banner');
    b.className = `banner ${cls}`;
    b.textContent = msg;
  }

  function parseModelsFromXml(xmlText) {
    try {
      const doc = new DOMParser().parseFromString(xmlText, 'application/xml');
      const m = doc.querySelector('TreeNodesModel');
      if (!m) return;
      const models = [];
      for (const el of m.children) {
        const type = el.tagName;
        const id = el.getAttribute('ID');
        if (!id) continue;
        const ports = [];
        for (const p of el.children) {
          if (p.tagName === 'input_port' || p.tagName === 'output_port' || p.tagName === 'inout_port') {
            ports.push({
              dir: p.tagName.replace('_port', ''),
              name: p.getAttribute('name') || '',
              type: p.getAttribute('type') || 'std::string',
              def: p.getAttribute('default') || '',
            });
          }
        }
        models.push({ group: type, id, type, ports });
      }
      if (models.length) state.treeModels = models;
    } catch (_e) {}
  }

  function allPaletteItems() {
    return [...BUILTIN_PALETTE, ...state.treeModels, ...state.draftModels];
  }

  function findModel(id) {
    return allPaletteItems().find((m) => m.id === id);
  }

  function renderPalette() {
    const q = ($('paletteFilter').value || '').toLowerCase();
    const list = $('paletteList');
    list.innerHTML = '';
    const groups = new Map();
    for (const item of allPaletteItems()) {
      if (q && !item.id.toLowerCase().includes(q) && !item.group.toLowerCase().includes(q)) continue;
      if (!groups.has(item.group)) groups.set(item.group, []);
      groups.get(item.group).push(item);
    }
    for (const [grp, items] of groups.entries()) {
      const div = document.createElement('div');
      div.className = 'pal-group';
      div.innerHTML = `<h3>${esc(grp)}</h3>`;
      for (const item of items) {
        const b = document.createElement('button');
        b.className = 'pal-item' + (state.selectedPaletteId === item.id ? ' on' : '') + (item.draft ? ' draft' : '');
        b.textContent = item.id;
        b.addEventListener('click', () => {
          state.selectedPaletteId = item.id;
          $('palettePicked').textContent = item.id;
          renderPalette();
        });
        div.appendChild(b);
      }
      list.appendChild(div);
    }
    $('palettePicked').textContent = state.selectedPaletteId || '—';
  }

  function domNodeToEd(el) {
    const attrs = {};
    for (const a of el.attributes) attrs[a.name] = a.value;
    const node = {
      _id: state.nextEditId++,
      tag: el.tagName,
      name: attrs.name || '',
      attrs,
      children: [],
    };
    for (const c of el.children) {
      node.children.push(domNodeToEd(c));
    }
    return node;
  }

  function parseXmlToBuilder(xmlText) {
    const doc = new DOMParser().parseFromString(xmlText, 'application/xml');
    const err = doc.querySelector('parsererror');
    if (err) throw new Error(err.textContent.trim());
    const root = doc.documentElement;
    if (!root || root.tagName !== 'root') throw new Error('Top element must be <root>');
    parseModelsFromXml(xmlText);
    const trees = {};
    const bts = root.querySelectorAll(':scope > BehaviorTree');
    if (!bts.length) throw new Error('No <BehaviorTree> found');
    bts.forEach((bt) => {
      const id = bt.getAttribute('ID') || 'Main';
      const first = bt.children[0];
      trees[id] = first ? domNodeToEd(first) : null;
    });
    state.trees = trees;
    state.edCollapsed.clear();
    state.mainTreeId = root.getAttribute('main_tree_to_execute') || Object.keys(trees)[0];
    state.activeTreeId = state.mainTreeId;
    state.selectedEditId = trees[state.activeTreeId]?._id || null;
    state.xmlDirty = false;
    $('xmlDirty').classList.add('hidden');
    renderTreeSelector();
    renderPalette();
    renderBuilder();
  }

  function edNodeToXml(node, indent) {
    const pad = '  '.repeat(indent);
    const attrs = { ...node.attrs };
    if (node.name) attrs.name = node.name;
    else delete attrs.name;
    const attrStr = Object.entries(attrs).map(([k, v]) => ` ${k}="${esc(v)}"`).join('');
    if (!node.children.length) {
      return `${pad}<${node.tag}${attrStr}/>`;
    }
    const inner = node.children.map((c) => edNodeToXml(c, indent + 1)).join('\n');
    return `${pad}<${node.tag}${attrStr}>\n${inner}\n${pad}</${node.tag}>`;
  }

  function modelsToXml() {
    const all = [...state.treeModels, ...state.draftModels];
    if (!all.length) return '';
    const lines = ['  <TreeNodesModel>'];
    for (const m of all) {
      if (!m.ports || !m.ports.length) {
        lines.push(`    <${m.type} ID="${esc(m.id)}"/>`);
      } else {
        lines.push(`    <${m.type} ID="${esc(m.id)}">`);
        for (const p of m.ports) {
          const def = p.def ? ` default="${esc(p.def)}"` : '';
          lines.push(`      <${p.dir}_port name="${esc(p.name)}" type="${esc(p.type)}"${def}/>`);
        }
        lines.push(`    </${m.type}>`);
      }
    }
    lines.push('  </TreeNodesModel>');
    return lines.join('\n');
  }

  function serializeBuilderToXml() {
    const lines = [`<root BTCPP_format="4" main_tree_to_execute="${esc(state.mainTreeId)}">`];
    for (const [id, root] of Object.entries(state.trees)) {
      lines.push(`  <BehaviorTree ID="${esc(id)}">`);
      if (root) lines.push(edNodeToXml(root, 2));
      lines.push('  </BehaviorTree>');
    }
    const mXml = modelsToXml();
    if (mXml) lines.push('\n' + mXml);
    lines.push('</root>\n');
    $('xmlText').value = lines.join('\n');
    state.xmlDirty = false;
    $('xmlDirty').classList.add('hidden');
  }

  function renderTreeSelector() {
    const sel = $('treeSelect');
    sel.innerHTML = '';
    for (const id of Object.keys(state.trees)) {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = id;
      if (id === state.activeTreeId) opt.selected = true;
      sel.appendChild(opt);
    }
  }

  function findEditParent(node, targetId, parent = null) {
    if (!node) return null;
    if (node._id === targetId) return { node, parent };
    for (const c of node.children) {
      const found = findEditParent(c, targetId, node);
      if (found) return found;
    }
    return null;
  }

  function checkEditorSafety() {
    const root = state.trees[state.mainTreeId];
    const chip = $('safetyCheck');
    const bad = (msg) => {
      chip.className = 'chip bad';
      chip.textContent = 'safety: ' + msg;
    };
    if (!root || root.tag !== 'ReactiveFallback') return bad('root must be ReactiveFallback');
    const g = root.children[0];
    if (!g || g.tag !== 'ReactiveSequence' || g.name !== 'SafetyBodyGuard') {
      return bad('1st child must be SafetyBodyGuard');
    }
    if (g.children.length !== 2 || g.children[0].tag !== 'IsBodyNotControllable' ||
        g.children[1].tag !== 'HaltAndClearMemory') {
      return bad('SafetyBodyGuard children altered');
    }
    if (g.children[0].attrs.estop !== '{estop}' || g.children[0].attrs.robot_mode !== '{robot_mode}') {
      return bad('estop/robot_mode ports altered');
    }
    chip.className = 'chip ok';
    chip.textContent = 'safety invariant OK';
  }

  let lastEditBounds = null;

  function renderBuilder() {
    const root = state.trees[state.activeTreeId];
    const visibleChildren = (node) => state.edCollapsed.has(node._id) ? [] : node.children;
    const layout = layoutTree(root, visibleChildren, state.edLayout);
    lastEditBounds = layout.bounds;
    renderTreeSvg($('editSvg'), state.edPanZoom, layout, {
      isEditor: true,
      selectedId: state.selectedEditId,
      getId: (node) => node._id,
      getCategory: (node) => (findModel(node.tag)?.type || 'Control'),
      getRegName: (node) => node.tag,
      getInstName: (node) => node.name || '',
      getSubtitle: (node) => Object.entries(node.attrs).filter(([key]) => key !== 'name').map(([key, val]) => `${key}=${val}`).join(' '),
      isUnknown: (node) => !findModel(node.tag),
      isCollapsed: (node) => state.edCollapsed.has(node._id),
      canCollapse: (node) => node.children.length > 0 && ['Control', 'Decorator', 'SubTree'].includes(findModel(node.tag)?.type || 'Control'),
      onToggleCollapsed: (node) => {
        if (state.edCollapsed.has(node._id)) state.edCollapsed.delete(node._id);
        else state.edCollapsed.add(node._id);
        state.edPanZoom.fitted = false;
        renderBuilder();
      },
      onSelect: (node) => {
        state.selectedEditId = node._id;
        renderBuilder();
        renderProperties();
      },
    });
    renderProperties();
    checkEditorSafety();
  }

  function renderProperties() {
    const root = state.trees[state.activeTreeId];
    const hit = findEditParent(root, state.selectedEditId);
    const body = $('propsBody');
    if (!hit) {
      body.innerHTML = '<span class="muted">Select a node in the builder.</span>';
      return;
    }
    const n = hit.node;
    const model = findModel(n.tag);
    body.innerHTML = `
      <label>Node ID</label>
      <input value="${esc(n.tag)}" disabled>
      <label>Instance name</label>
      <input id="propInstName" value="${esc(n.name || '')}" placeholder="(optional)">
      <h3>Ports</h3>
      <div id="propPorts"></div>
    `;
    $('propInstName').addEventListener('input', (e) => {
      n.name = e.target.value;
      if (n.name) n.attrs.name = n.name;
      else delete n.attrs.name;
      serializeBuilderToXml();
      renderBuilder();
    });

    const portWrap = $('propPorts');
    const knownNames = new Set();
    if (model && model.ports) {
      for (const p of model.ports) {
        knownNames.add(p.name);
        const row = document.createElement('div');
        row.className = 'prop-port';
        const val = n.attrs[p.name] !== undefined ? n.attrs[p.name] : '';
        row.innerHTML = `
          <div class="pp-head"><span>${esc(p.name)}</span><span class="dir">${esc(p.dir)} · ${esc(p.type)}</span></div>
          <input value="${esc(val)}" placeholder="${esc(p.def || '{blackboard_key}')}">
        `;
        row.querySelector('input').addEventListener('input', (e) => {
          if (e.target.value === '') delete n.attrs[p.name];
          else n.attrs[p.name] = e.target.value;
          serializeBuilderToXml();
          renderBuilder();
        });
        portWrap.appendChild(row);
      }
    }
    for (const [k, v] of Object.entries(n.attrs)) {
      if (k === 'name' || knownNames.has(k)) continue;
      const row = document.createElement('div');
      row.className = 'prop-row';
      row.innerHTML = `<input value="${esc(k)}" disabled><input value="${esc(v)}"><button class="danger">×</button>`;
      row.querySelectorAll('input')[1].addEventListener('input', (e) => {
        n.attrs[k] = e.target.value;
        serializeBuilderToXml();
        renderBuilder();
      });
      row.querySelector('button').addEventListener('click', () => {
        delete n.attrs[k];
        serializeBuilderToXml();
        renderBuilder();
      });
      portWrap.appendChild(row);
    }
  }

  function makeEditorNode(id) {
    const model = findModel(id);
    const attrs = {};
    if (model && model.ports) {
      for (const p of model.ports) {
        if (p.def) attrs[p.name] = p.def;
      }
    }
    return { _id: state.nextEditId++, tag: id, name: '', attrs, children: [] };
  }

  $('opAddChild').addEventListener('click', () => {
    const root = state.trees[state.activeTreeId];
    const hit = findEditParent(root, state.selectedEditId);
    if (!hit || !state.selectedPaletteId) return;
    const child = makeEditorNode(state.selectedPaletteId);
    hit.node.children.push(child);
    state.selectedEditId = child._id;
    serializeBuilderToXml();
    renderBuilder();
  });

  $('opAddSibling').addEventListener('click', () => {
    const root = state.trees[state.activeTreeId];
    const hit = findEditParent(root, state.selectedEditId);
    if (!hit || !hit.parent || !state.selectedPaletteId) return;
    const idx = hit.parent.children.indexOf(hit.node);
    const sib = makeEditorNode(state.selectedPaletteId);
    hit.parent.children.splice(idx + 1, 0, sib);
    state.selectedEditId = sib._id;
    serializeBuilderToXml();
    renderBuilder();
  });

  $('opWrap').addEventListener('click', () => {
    const root = state.trees[state.activeTreeId];
    const hit = findEditParent(root, state.selectedEditId);
    if (!hit || !state.selectedPaletteId) return;
    const wrapper = makeEditorNode(state.selectedPaletteId);
    wrapper.children.push(hit.node);
    if (!hit.parent) {
      state.trees[state.activeTreeId] = wrapper;
    } else {
      const idx = hit.parent.children.indexOf(hit.node);
      hit.parent.children[idx] = wrapper;
    }
    state.selectedEditId = wrapper._id;
    serializeBuilderToXml();
    renderBuilder();
  });

  $('opUp').addEventListener('click', () => {
    const hit = findEditParent(state.trees[state.activeTreeId], state.selectedEditId);
    if (!hit || !hit.parent) return;
    const arr = hit.parent.children;
    const idx = arr.indexOf(hit.node);
    if (idx <= 0) return;
    [arr[idx - 1], arr[idx]] = [arr[idx], arr[idx - 1]];
    serializeBuilderToXml();
    renderBuilder();
  });

  $('opDown').addEventListener('click', () => {
    const hit = findEditParent(state.trees[state.activeTreeId], state.selectedEditId);
    if (!hit || !hit.parent) return;
    const arr = hit.parent.children;
    const idx = arr.indexOf(hit.node);
    if (idx < 0 || idx >= arr.length - 1) return;
    [arr[idx], arr[idx + 1]] = [arr[idx + 1], arr[idx]];
    serializeBuilderToXml();
    renderBuilder();
  });

  $('opDelete').addEventListener('click', () => {
    const hit = findEditParent(state.trees[state.activeTreeId], state.selectedEditId);
    if (!hit || !hit.parent) return;
    const arr = hit.parent.children;
    const idx = arr.indexOf(hit.node);
    arr.splice(idx, 1);
    state.selectedEditId = hit.parent._id;
    serializeBuilderToXml();
    renderBuilder();
  });

  $('edFit').addEventListener('click', () => fitTreeView($('editSvg'), state.edPanZoom, lastEditBounds));
  $('paletteFilter').addEventListener('input', renderPalette);
  $('treeSelect').addEventListener('change', (e) => {
    state.activeTreeId = e.target.value;
    state.selectedEditId = state.trees[state.activeTreeId]?._id || null;
    state.edPanZoom.fitted = false;
    renderBuilder();
  });

  // XML operations
  async function loadXmlFromServer() {
    try {
      const res = await fetch('/api/xml');
      const data = await res.json();
      if (!data.ok) return showBanner('bad', data.message || 'Failed to read XML');
      state.xmlPath = data.path || '';
      $('xmlPath').textContent = state.xmlPath;
      $('xmlText').value = data.xml;
      parseXmlToBuilder(data.xml);
      showBanner('info', `Loaded ${state.xmlPath}`);
    } catch (err) {
      showBanner('bad', `Error loading XML: ${err.message}`);
    }
  }

  function snapshotToEd(byUid, uid) {
    const n = byUid.get(uid);
    if (!n) return null;
    const attrs = { ...(n.ports || {}) };
    if (n.name && n.name !== n.registration_name) attrs.name = n.name;
    return {
      _id: state.nextEditId++,
      tag: n.registration_name || n.name,
      name: n.name || '',
      attrs,
      children: (n.children_uids || []).map((c) => snapshotToEd(byUid, c)).filter(Boolean),
    };
  }

  $('loadFileBtn').addEventListener('click', loadXmlFromServer);
  $('loadLiveBtn').addEventListener('click', () => {
    const snap = state.frames[state.viewIdx];
    if (!snap || !snap.nodes || !snap.nodes.length) {
      return showBanner('bad', 'No live snapshot available yet.');
    }
    const byUid = new Map(snap.nodes.map((n) => [n.uid, n]));
    const edRoot = snapshotToEd(byUid, snap.root_uid ?? snap.nodes[0].uid);
    state.trees = { [state.mainTreeId]: edRoot };
    state.edCollapsed.clear();
    state.activeTreeId = state.mainTreeId;
    state.selectedEditId = edRoot?._id || null;
    state.edPanZoom.fitted = false;
    renderTreeSelector();
    serializeBuilderToXml();
    renderBuilder();
    showBanner('info', 'Rebuilt editor tree from live snapshot.');
  });

  $('xmlText').addEventListener('input', () => {
    state.xmlDirty = true;
    $('xmlDirty').classList.remove('hidden');
  });

  $('xmlParseBtn').addEventListener('click', () => {
    try {
      parseXmlToBuilder($('xmlText').value);
      showBanner('ok', 'Parsed XML into visual builder.');
    } catch (err) {
      showBanner('bad', `XML parse error: ${err.message}`);
    }
  });

  $('xmlValidateBtn').addEventListener('click', async () => {
    const res = await fetch('/api/tree/validate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ xml: $('xmlText').value }),
    });
    const data = await res.json();
    showBanner(data.ok ? 'ok' : 'bad', data.message);
  });

  $('xmlApplyBtn').addEventListener('click', async () => {
    const res = await fetch('/api/tree/apply', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ xml: $('xmlText').value }),
    });
    const data = await res.json();
    showBanner(data.ok ? 'ok' : 'bad', data.message);
  });

  $('xmlReloadBtn').addEventListener('click', async () => {
    const res = await fetch('/api/tree/reload', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: '{}',
    });
    const data = await res.json();
    showBanner(data.ok ? 'ok' : 'bad', data.message);
  });

  $('xmlDownloadBtn').addEventListener('click', () => {
    const blob = new Blob([$('xmlText').value], { type: 'application/xml' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'soccer_bt.xml';
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // -------------------------------------------------------------------------
  // Custom Node C++ Generator
  // -------------------------------------------------------------------------
  function renderGenPorts() {
    const tbody = $('genPorts');
    tbody.innerHTML = '';
    state.genPorts.forEach((p, idx) => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td><select class="g-dir">
          <option value="input"${p.dir === 'input' ? ' selected' : ''}>input</option>
          <option value="output"${p.dir === 'output' ? ' selected' : ''}>output</option>
          <option value="inout"${p.dir === 'inout' ? ' selected' : ''}>inout</option>
        </select></td>
        <td><input class="g-type" list="cppTypes" value="${esc(p.type)}"></td>
        <td><input class="g-name" value="${esc(p.name)}"></td>
        <td><input class="g-def" value="${esc(p.def)}"></td>
        <td><button type="button" class="danger">×</button></td>
      `;
      tr.querySelector('.g-dir').addEventListener('change', (e) => { p.dir = e.target.value; updateGenCode(); });
      tr.querySelector('.g-type').addEventListener('input', (e) => { p.type = e.target.value; updateGenCode(); });
      tr.querySelector('.g-name').addEventListener('input', (e) => { p.name = e.target.value; updateGenCode(); });
      tr.querySelector('.g-def').addEventListener('input', (e) => { p.def = e.target.value; updateGenCode(); });
      tr.querySelector('button').addEventListener('click', () => {
        state.genPorts.splice(idx, 1);
        renderGenPorts();
        updateGenCode();
      });
      tbody.appendChild(tr);
    });
  }

  function buildGeneratedCode() {
    const id = ($('genId').value || '').trim();
    const base = $('genBase').value;
    const ns = ($('genNs').value || 'humanoid_task_bt').trim();
    const useCtx = $('genCtx').checked;
    const desc = ($('genDesc').value || '').trim();
    const identRe = /^[A-Za-z_][A-Za-z0-9_]*$/;

    if (!identRe.test(id)) return { error: 'Node ID must be a valid C++ identifier.' };
    if (!identRe.test(ns)) return { error: 'Namespace must be a valid C++ identifier.' };
    for (const p of state.genPorts) {
      if (!identRe.test(p.name)) return { error: `Invalid port name "${p.name}".` };
      if (!p.type.trim()) return { error: `Port "${p.name}" needs a C++ type.` };
    }

    const baseHeader = base === 'ConditionNode' ? 'condition_node.h' : 'action_node.h';
    const ctorExtra = useCtx ? ',\n               std::shared_ptr<RuntimeContext> ctx' : '';
    const ctorArg = useCtx ? ', std::shared_ptr<RuntimeContext> ctx' : '';
    const memberCtx = useCtx ? '\n  std::shared_ptr<RuntimeContext> ctx_;' : '';
    const initCtx = useCtx ? ', ctx_(std::move(ctx))' : '';

    const portLines = state.genPorts.map((p) => {
      const cls = p.dir === 'input' ? 'InputPort' : (p.dir === 'output' ? 'OutputPort' : 'BidirectionalPort');
      if (p.dir === 'input' && p.def) {
        const defLit = p.type === 'std::string' ? `"${p.def}"` : p.def;
        return `    BT::${cls}<${p.type}>("${p.name}", ${defLit}, "")`;
      }
      return `    BT::${cls}<${p.type}>("${p.name}")`;
    }).join(',\n');

    const methodsHpp = base === 'StatefulActionNode'
      ? `  BT::NodeStatus onStart() override;\n  BT::NodeStatus onRunning() override;\n  void onHalted() override;`
      : `  BT::NodeStatus tick() override;`;

    const snake = id.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase();

    const hpp = `#pragma once

#include <memory>
#include <string>

#include <behaviortree_cpp/${baseHeader}>
${useCtx ? '#include "humanoid_task_bt/types.hpp"\n' : ''}
namespace ${ns}
{

// ${desc}
class ${id} : public BT::${base}
{
public:
  ${id}(const std::string& name, const BT::NodeConfig& config${ctorExtra});

  static BT::PortsList providedPorts();
${methodsHpp}

private:${memberCtx}
};

}  // namespace ${ns}
`;

    const portReads = state.genPorts
      .filter((p) => p.dir !== 'output')
      .map((p) => `  const auto ${p.name} = getInput<${p.type}>("${p.name}");`)
      .join('\n');

    const methodsCpp = base === 'StatefulActionNode'
      ? `BT::NodeStatus ${id}::onStart()
{
  return onRunning();
}

BT::NodeStatus ${id}::onRunning()
{
${portReads || '  // TODO: implement state check'}
  return BT::NodeStatus::RUNNING;
}

void ${id}::onHalted()
{
}`
      : `BT::NodeStatus ${id}::tick()
{
${portReads || '  // TODO: implement node logic'}
  return BT::NodeStatus::SUCCESS;
}`;

    const cpp = `#include "humanoid_task_bt/${snake}.hpp"

#include <utility>

namespace ${ns}
{

${id}::${id}(const std::string& name, const BT::NodeConfig& config${ctorArg})
: BT::${base}(name, config)${initCtx}
{}

BT::PortsList ${id}::providedPorts()
{
  return {
${portLines}
  };
}

${methodsCpp}

}  // namespace ${ns}
`;

    const reg = useCtx
      ? `factory.registerNodeType<${ns}::${id}>("${id}", ctx);`
      : `factory.registerNodeType<${ns}::${id}>("${id}");`;

    const modelCat = base === 'ConditionNode' ? 'Condition' : 'Action';
    const modelPorts = state.genPorts.map((p) => {
      const def = p.def ? ` default="${esc(p.def)}"` : '';
      return `  <${p.dir}_port name="${esc(p.name)}" type="${esc(p.type)}"${def}/>`;
    }).join('\n');
    const model = state.genPorts.length
      ? `<${modelCat} ID="${id}">\n${modelPorts}\n</${modelCat}>`
      : `<${modelCat} ID="${id}"/>`;

    const fileMap = {
      hpp: `${snake}.hpp`,
      cpp: `${snake}.cpp`,
      reg: 'registerSoccerNodes.cpp',
      model: 'TreeNodesModel.xml',
    };
    return { id, modelCat, hpp, cpp, reg, model, fileName: fileMap[state.genOutTab] };
  }

  function updateGenCode() {
    const out = buildGeneratedCode();
    if (out.error) {
      $('genErr').textContent = out.error;
      $('genCode').textContent = '';
      $('genFileName').textContent = '';
      return;
    }
    $('genErr').textContent = '';
    $('genCode').textContent = out[state.genOutTab] || '';
    $('genFileName').textContent = out.fileName;
  }

  $('genAddPort').addEventListener('click', () => {
    state.genPorts.push({ dir: 'input', type: 'double', name: 'new_port', def: '' });
    renderGenPorts();
    updateGenCode();
  });
  ['genId', 'genBase', 'genNs', 'genCtx', 'genDesc'].forEach((id) => {
    $(id).addEventListener('input', updateGenCode);
    $(id).addEventListener('change', updateGenCode);
  });
  $('genTabs').querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      state.genOutTab = b.dataset.out;
      $('genTabs').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
      updateGenCode();
    });
  });
  $('genCopy').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText($('genCode').textContent);
      showBanner('info', `Copied ${$('genFileName').textContent} snippet.`);
    } catch (_e) {
      showBanner('bad', 'Clipboard write unavailable in this browser context.');
    }
  });
  $('genDownload').addEventListener('click', () => {
    const text = $('genCode').textContent;
    if (!text) return;
    const blob = new Blob([text], { type: 'text/plain' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = $('genFileName').textContent || 'node.txt';
    a.click();
    URL.revokeObjectURL(a.href);
  });
  $('genToPalette').addEventListener('click', () => {
    const out = buildGeneratedCode();
    if (out.error) return showBanner('bad', out.error);
    state.draftModels = state.draftModels.filter((m) => m.id !== out.id);
    state.draftModels.push({
      group: out.modelCat,
      id: out.id,
      type: out.modelCat,
      draft: true,
      ports: state.genPorts.map((p) => ({ ...p })),
    });
    state.selectedPaletteId = out.id;
    renderPalette();
    showBanner('info', `Added draft node "${out.id}" to palette (compile C++ before hot-reloading).`);
  });

  // -------------------------------------------------------------------------
  // Init
  // -------------------------------------------------------------------------
  attachPanZoom($('treeSvg'), state.monPanZoom);
  attachPanZoom($('editSvg'), state.edPanZoom);
  renderPalette();
  renderGenPorts();
  updateGenCode();
  updatePubCli();
  pollSnapshot();
  setInterval(pollSnapshot, POLL_MS);
}());
