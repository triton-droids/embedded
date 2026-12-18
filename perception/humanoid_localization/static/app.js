'use strict';

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const els = {
  badge: $('#connectionBadge'), port: $('#serialPort'), voltage: $('#busVoltage'), age: $('#stateAge'),
  estop: $('#estop'), banner: $('#estopBanner'), release: $('#releaseEstop'), center: $('#centerAll'),
  torque: $('#torqueAll'), trackBtn: $('#trackToggle'), trackBadge: $('#trackBadge'), causalBadge: $('#causalBadge'), speed: $('#speedSlider'), speedValue: $('#speedValue'), cards: $('#motorCards'),
  template: $('#motorTemplate'), log: $('#eventLog'), clearLog: $('#clearLog'), toasts: $('#toastStack')
};
const app = { state: null, cards: new Map(), pollBusy: false, disconnected: true, lastError: '', lastTrackEnabled: false, speedTimer: 0, speedDragging: false };
const clamp = (value, min, max) => Math.min(max, Math.max(min, Number(value)));
const finite = (value, fallback = 0) => Number.isFinite(Number(value)) ? Number(value) : fallback;
const ticksToDeg = ticks => (finite(ticks) - 2048) * 360 / 4096;
const esc = value => String(value ?? '').replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
const stamp = () => new Date().toLocaleTimeString('zh-CN', { hour12: false });

function logEvent(message, level = 'info', toast = false) {
  const item = document.createElement('li');
  item.innerHTML = `<time>${stamp()}</time><span class="${level}">${level.toUpperCase()}</span><span>${esc(message)}</span>`;
  els.log.prepend(item);
  while (els.log.children.length > 80) els.log.lastElementChild.remove();
  if (toast) showToast(message, level);
}

function showToast(message, level = 'info') {
  const toast = document.createElement('div');
  toast.className = `toast ${level}`;
  toast.textContent = message;
  els.toasts.append(toast);
  setTimeout(() => toast.remove(), 4200);
}

async function api(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: 'no-store'
  });
  let payload = {};
  try { payload = await response.json(); } catch (_) { /* empty response is valid */ }
  if (!response.ok) {
    const message = payload.error || `${response.status} ${response.statusText}`;
    if (response.status === 409) throw new Error(`E-STOP 已锁定：${message}`);
    throw new Error(message);
  }
  return payload;
}

async function command(path, body, successMessage = '') {
  try {
    await api(path, body);
    if (successMessage) logEvent(successMessage);
    return true;
  } catch (error) {
    logEvent(error.message, 'error', true);
    return false;
  }
}

function rawFromSlider(motor, sliderValue) {
  const value = clamp(sliderValue, motor.soft_min, motor.soft_max);
  const raw = motor.invert ? finite(motor.soft_min) + finite(motor.soft_max) - value : value;
  return Math.round(clamp(raw, motor.soft_min, motor.soft_max));
}

function sliderFromRaw(motor, rawValue) {
  const raw = clamp(rawValue, motor.soft_min, motor.soft_max);
  return Math.round(motor.invert ? finite(motor.soft_min) + finite(motor.soft_max) - raw : raw);
}

function sendMove(card, final = false) {
  const motor = card.motor;
  const target = rawFromSlider(motor, card.slider.value);
  const now = performance.now();
  const execute = () => {
    card.lastSent = performance.now();
    card.pendingTimer = 0;
    command('/api/move', { name: motor.name, target, speed: finite(app.state?.speed, 300) });
  };
  clearTimeout(card.pendingTimer);
  if (final || now - card.lastSent >= 40) execute();
  else card.pendingTimer = setTimeout(execute, 40 - (now - card.lastSent));
  updateCommandReadout(card, target);
}

function updateCommandReadout(card, raw = rawFromSlider(card.motor, card.slider.value)) {
  card.command.textContent = `${card.slider.value} slider → ${raw} tick · ${ticksToDeg(raw).toFixed(1)}°`;
}

function addStepButtons(card) {
  [-10, -5, -1, 0, 1, 5, 10].forEach(degrees => {
    const button = document.createElement('button');
    button.className = `button small${degrees === 0 ? ' primary' : ''}`;
    button.textContent = degrees === 0 ? '回中' : `${degrees > 0 ? '+' : ''}${degrees}°`;
    button.addEventListener('click', () => {
      const m = card.motor;
      const sign = m.invert ? -1 : 1;
      const base = degrees === 0 ? 2048 : finite(m.target, m.pos) + sign * degrees * 4096 / 360;
      const target = Math.round(clamp(base, m.soft_min, m.soft_max));
      if (target !== Math.round(base)) logEvent(`${m.name}: 指令已钳位至 ${target} tick`, 'warn', true);
      card.slider.value = sliderFromRaw(m, target);
      card.settleUntil = performance.now() + 250;
      updateCommandReadout(card, target);
      command('/api/move', { name: m.name, target, speed: finite(app.state?.speed, 300) });
    });
    card.steps.append(button);
  });
}

function createMotorCard(motor) {
  const node = els.template.content.firstElementChild.cloneNode(true);
  node.dataset.name = motor.name;
  $('h3', node).textContent = motor.name;
  $('.motor-id', node).textContent = `ID ${motor.id}`;
  const card = {
    node, motor, dragging: false, settleUntil: 0, lastSent: 0, pendingTimer: 0,
    online: $('.online-badge', node), torque: $('[data-action="torque"]', node), invert: $('[data-action="invert"]', node),
    moving: $('.moving-state', node), telemetry: $('.telemetry', node), slider: $('[data-action="move"]', node),
    centerMark: $('.center-mark', node), actual: $('.actual-marker', node), command: $('[data-part="command"]', node), limits: $('[data-part="limits"]', node),
    exact: $('[data-action="exact"]', node), softMin: $('[data-action="softMin"]', node), softMax: $('[data-action="softMax"]', node),
    steps: $('.step-buttons', node), leftLabel: $('[data-part="leftLabel"]', node), rightLabel: $('[data-part="rightLabel"]', node)
  };
  card.slider.addEventListener('pointerdown', event => { card.dragging = true; event.currentTarget.setPointerCapture?.(event.pointerId); });
  card.slider.addEventListener('input', () => { updateCommandReadout(card); sendMove(card); });
  const finishDrag = () => { card.dragging = false; card.settleUntil = performance.now() + 250; sendMove(card, true); };
  card.slider.addEventListener('pointerup', finishDrag);
  card.slider.addEventListener('pointercancel', finishDrag);
  card.slider.addEventListener('change', () => sendMove(card, true));
  card.torque.addEventListener('change', async () => {
    const ok = await command('/api/torque', { name: card.motor.name, enable: card.torque.checked });
    if (!ok) card.torque.checked = !card.torque.checked;
  });
  card.invert.addEventListener('change', async () => {
    const ok = await command('/api/limits', { name: card.motor.name, invert: card.invert.checked }, `${card.motor.name}: 反转方向已${card.invert.checked ? '开启' : '关闭'}`);
    if (!ok) card.invert.checked = !card.invert.checked;
  });
  $('[data-action="apply"]', node).addEventListener('click', () => moveExact(card));
  card.exact.addEventListener('keydown', event => { if (event.key === 'Enter') moveExact(card); });
  $('[data-action="saveLimits"]', node).addEventListener('click', () => saveLimits(card, finite(card.softMin.value), finite(card.softMax.value)));
  $('[data-action="setMin"]', node).addEventListener('click', () => {
    const m = card.motor;
    if (m.invert) saveLimits(card, m.soft_min, m.pos);
    else saveLimits(card, m.pos, m.soft_max);
  });
  $('[data-action="setMax"]', node).addEventListener('click', () => {
    const m = card.motor;
    if (m.invert) saveLimits(card, m.pos, m.soft_max);
    else saveLimits(card, m.soft_min, m.pos);
  });
  $('[data-action="restore"]', node).addEventListener('click', () => saveLimits(card, card.motor.eeprom_min, card.motor.eeprom_max));
  addStepButtons(card);
  app.cards.set(motor.name, card);
  return card;
}

function moveExact(card) {
  const entered = Math.round(finite(card.exact.value, card.motor.target));
  const target = Math.round(clamp(entered, card.motor.soft_min, card.motor.soft_max));
  if (target !== entered) logEvent(`${card.motor.name}: ${entered} 已严格钳位为 ${target} tick`, 'warn', true);
  card.slider.value = sliderFromRaw(card.motor, target);
  updateCommandReadout(card, target);
  command('/api/move', { name: card.motor.name, target, speed: finite(app.state?.speed, 300) });
}

async function saveLimits(card, minValue, maxValue) {
  const eMin = finite(card.motor.eeprom_min), eMax = finite(card.motor.eeprom_max);
  const softMin = Math.round(clamp(minValue, eMin, eMax));
  const softMax = Math.round(clamp(maxValue, eMin, eMax));
  if (softMin >= softMax) return logEvent(`${card.motor.name}: soft_min 必须小于 soft_max`, 'error', true);
  if (softMin !== Math.round(minValue) || softMax !== Math.round(maxValue)) logEvent(`${card.motor.name}: 软限位已钳位到 EEPROM 范围`, 'warn', true);
  await command('/api/limits', { name: card.motor.name, soft_min: softMin, soft_max: softMax, invert: card.invert.checked }, `${card.motor.name}: 软限位已保存 [${softMin}, ${softMax}]`);
}

function telemetryHtml(motor) {
  const pos = motor.pos == null ? '—' : `${finite(motor.pos)} tick / ${finite(motor.deg, ticksToDeg(motor.pos)).toFixed(1)}°`;
  const tgt = motor.target == null ? '—' : `${finite(motor.target)} tick / ${finite(motor.target_deg, ticksToDeg(motor.target)).toFixed(1)}°`;
  const items = [
    ['实测位置', pos],
    ['目标位置', tgt],
    ['电压', `${finite(motor.volt).toFixed(1)} V`], ['温度', `${finite(motor.temp).toFixed(0)} °C`],
    ['负载', `${(finite(motor.load) / 10).toFixed(1)} %`], ['状态', motor.moving ? 'MOVING' : 'IDLE']
  ];
  return items.map(([label, value]) => `<div><small>${label}</small><b>${esc(value)}</b></div>`).join('');
}

function updateMotor(motor) {
  let card = app.cards.get(motor.name);
  if (!card) { card = createMotorCard(motor); els.cards.replaceChildren(...[...app.cards.values()].map(item => item.node)); }
  card.motor = motor;
  card.online.textContent = motor.online ? 'ONLINE' : 'OFFLINE';
  card.online.className = `online-badge ${motor.online ? 'online' : 'offline'}`;
  card.torque.checked = Boolean(motor.torque);
  card.invert.checked = Boolean(motor.invert);
  card.moving.textContent = motor.moving ? '● 运动中' : '静止';
  card.telemetry.innerHTML = telemetryHtml(motor);
  const sMin = finite(motor.soft_min, 0), sMax = finite(motor.soft_max, 4095);
  const eMin = finite(motor.eeprom_min, 0), eMax = finite(motor.eeprom_max, 4095);
  card.slider.min = sMin; card.slider.max = sMax; card.slider.step = 1;
  card.leftLabel.textContent = motor.name === 'yaw' ? `← 左转 (小) ${sMin}` : `← 减小 ${sMin}`;
  card.rightLabel.textContent = motor.name === 'yaw' ? `${sMax} 右转 (大) →` : `${sMax} 增大 →`;
  const span = Math.max(1, sMax - sMin);
  const actualSlider = sliderFromRaw(motor, finite(motor.pos, 2048));
  card.actual.style.left = `${clamp((actualSlider - sMin) / span * 100, 0, 100)}%`;
  if (2048 >= sMin && 2048 <= sMax) {
    const centerSlider = sliderFromRaw(motor, 2048);
    card.centerMark.hidden = false;
    card.centerMark.style.left = `${clamp((centerSlider - sMin) / span * 100, 0, 100)}%`;
  } else {
    card.centerMark.hidden = true;
  }
  card.limits.textContent = `软限位 [${sMin}, ${sMax}] · EEPROM [${eMin}, ${eMax}]`;
  card.exact.min = sMin; card.exact.max = sMax;
  card.softMin.min = card.softMax.min = eMin;
  card.softMin.max = card.softMax.max = eMax;
  if (document.activeElement !== card.softMin) card.softMin.value = sMin;
  if (document.activeElement !== card.softMax) card.softMax.value = sMax;
  if (!card.dragging && performance.now() >= card.settleUntil) {
    const tgt = finite(motor.target, finite(motor.pos, 2048));
    card.slider.value = sliderFromRaw(motor, tgt);
    if (document.activeElement !== card.exact) card.exact.value = Math.round(tgt);
  }
  updateCommandReadout(card);
  const motionBlocked = !motor.online || Boolean(app.state?.estop);
  card.slider.disabled = motionBlocked;
  card.exact.disabled = motionBlocked;
  $('[data-action="apply"]', card.node).disabled = motionBlocked;
  $$('button', card.steps).forEach(btn => { btn.disabled = motionBlocked; });
}

function dialAngleDeg(motor, tick) {
  const deg = ticksToDeg(tick);
  return clamp(motor.invert ? -deg : deg, -135, 135);
}

function polarDeg(angleDeg, radius) {
  const rad = angleDeg * Math.PI / 180;
  return { x: 130 + Math.sin(rad) * radius, y: 125 - Math.cos(rad) * radius };
}

function sectorPath(motor) {
  const a1 = dialAngleDeg(motor, motor.soft_min);
  const a2 = dialAngleDeg(motor, motor.soft_max);
  const lo = Math.min(a1, a2), hi = Math.max(a1, a2);
  const start = polarDeg(lo, 88), end = polarDeg(hi, 88);
  const largeArc = (hi - lo) > 180 ? 1 : 0;
  return `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} A 88 88 0 ${largeArc} 1 ${end.x.toFixed(1)} ${end.y.toFixed(1)}`;
}

function updateDial(id, motor) {
  if (!motor) return;
  const svg = $(`#${id}`);
  const actualRawDeg = ticksToDeg(motor.pos), targetRawDeg = ticksToDeg(motor.target ?? motor.pos);
  const actualDial = dialAngleDeg(motor, motor.pos);
  const targetDial = dialAngleDeg(motor, motor.target ?? motor.pos);
  $('[data-part="sector"]', svg).setAttribute('d', sectorPath(motor));
  $('[data-part="actual"]', svg).style.transform = `rotate(${actualDial}deg)`;
  $('[data-part="target"]', svg).style.transform = `rotate(${targetDial}deg)`;
  $('[data-part="value"]', svg).textContent = `${actualRawDeg.toFixed(1)}° / ${targetRawDeg.toFixed(1)}°`;
}

function updateGlobal(state) {
  els.badge.textContent = state.connected ? (state.mock ? '模拟模式' : '已连接') : '已断开';
  els.badge.className = `badge ${state.connected ? (state.mock ? 'mock' : 'connected') : 'offline'}`;
  els.port.textContent = state.port || '—';
  const volts = (state.motors || []).map(m => finite(m.volt)).filter(value => value > 0);
  els.voltage.textContent = volts.length ? `${(volts.reduce((a, b) => a + b, 0) / volts.length).toFixed(1)} V` : '— V';
  if (state.timestamp) {
    const tsMs = state.timestamp < 1e12 ? state.timestamp * 1000 : state.timestamp;
    els.age.textContent = `${Math.max(0, Math.round(Date.now() - tsMs))} ms`;
  } else {
    els.age.textContent = '实时';
  }
  els.banner.hidden = !state.estop;
  els.center.disabled = Boolean(state.estop) || !state.connected;
  els.speed.min = finite(state.speed_min, 30); els.speed.max = finite(state.speed_max, 650);
  if (!app.speedDragging) els.speed.value = finite(state.speed, 300);
  updateSpeedLabel();
  const motors = state.motors || [];
  motors.forEach(updateMotor);
  updateDial('yawDial', motors.find(m => m.name === 'yaw'));
  updateDial('pitchDial', motors.find(m => m.name === 'pitch'));
  const allTorque = motors.length && motors.every(m => m.torque);
  els.torque.textContent = allTorque ? '全部卸力' : '全部使能';
  els.torque.dataset.enable = String(!allTorque);
  const trk = state.track || {};
  const trkOn = Boolean(trk.enabled);
  const trkLocked = Boolean(trk.locked);
  els.trackBtn.textContent = trkOn ? '停止追球' : '自动追球: 关';
  els.trackBtn.className = trkOn ? 'button tracking-on' : 'button';
  els.trackBtn.dataset.enable = String(!trkOn);
  els.trackBtn.disabled = Boolean(state.estop) || !state.connected || (trk.available === false);
  if (trkOn && trk.coasting) {
    els.trackBadge.textContent = `预测续追 #${trk.target_id ?? '?'} (${trk.coast_frames || 1}f)`;
    els.trackBadge.className = 'badge track-search';
  } else if (trkOn && trkLocked) {
    const dStr = trk.depth_m != null ? ` · ${finite(trk.depth_m).toFixed(2)}m(${trk.depth_src || ''})` : '';
    els.trackBadge.textContent = `3D追球 #${trk.target_id ?? '?'}${dStr} · 误差(${finite(trk.err_yaw_deg).toFixed(1)}°,${finite(trk.err_pitch_deg).toFixed(1)}°)`;
    els.trackBadge.className = 'badge track-lock';
  } else if (trkOn && trk.mode === 'causal_couple') {
    const cname = trk.causal?.regime === 'trap' ? '踩球锁定脚下' : '盘带跟随脚部';
    els.trackBadge.textContent = `因果接管: ${cname}`;
    els.trackBadge.className = 'badge track-causal';
  } else if (trkOn && trk.mode === 'hold_occ') {
    els.trackBadge.textContent = '中部遮挡: 原地防踢变向等待…';
    els.trackBadge.className = 'badge track-search';
  } else if (trkOn && trk.mode === 'follow') {
    els.trackBadge.textContent = '边缘失锁: 3D 定向续追…';
    els.trackBadge.className = 'badge track-search';
  } else if (trkOn && trk.mode === 'scan') {
    els.trackBadge.textContent = `之字形扫视 (第${trk.scan_round || 1}/${trk.scan_max_rounds || 10}轮 · ${trk.scan_leg || 1}/4)`;
    els.trackBadge.className = 'badge track-scan';
  } else if (trkOn && trk.mode === 'cooldown') {
    els.trackBadge.textContent = `扫视间歇 (已完成 ${trk.scan_round || 1}/${trk.scan_max_rounds || 10} 轮)`;
    els.trackBadge.className = 'badge track-off';
  } else if (trkOn) {
    els.trackBadge.textContent = '追球: 等待目标';
    els.trackBadge.className = 'badge track-search';
  } else if (trkLocked) {
    const dStr2 = trk.depth_m != null ? ` ${finite(trk.depth_m).toFixed(2)}m(${trk.depth_src || ''})` : '';
    els.trackBadge.textContent = `已见球 #${trk.target_id ?? '?'}${dStr2} (未追踪)`;
    els.trackBadge.className = 'badge track-off';
  } else {
    els.trackBadge.textContent = '追球: 关闭';
    els.trackBadge.className = 'badge track-off';
  }
  if (app.lastTrackEnabled && !trkOn) {
    logEvent('自动追球已停止', 'info');
  }
  const cs = trk.causal || {};
  const cMap = { free: '自由滚动', dribble: '盘带', trap: '踩球/停球', kick_pass: '踢球/传球' };
  const cReg = cs.regime || 'free';
  const cPct = Math.round(finite(cs.confidence, 0) * 100);
  if (els.causalBadge) {
    els.causalBadge.textContent = `因果: ${cMap[cReg] || cReg} ${cPct}%`;
    els.causalBadge.className = cReg === 'free' ? 'badge track-off' : (cReg === 'kick_pass' ? 'badge track-search' : 'badge track-causal');
  }
  app.lastTrackEnabled = trkOn;
}

function updateSpeedLabel() {
  const speed = finite(els.speed.value, 300), deg = speed * 360 / 4096, rad = deg * Math.PI / 180;
  els.speedValue.textContent = `${Math.round(speed)} tick/s · ${deg.toFixed(1)} deg/s · ${rad.toFixed(2)} rad/s`;
}

async function poll() {
  if (app.pollBusy) return;
  app.pollBusy = true;
  try {
    const state = await api('/api/state');
    app.state = state;
    updateGlobal(state);
    if (app.disconnected) logEvent(state.mock ? '模拟模式已连接' : '控制器已连接');
    app.disconnected = false;
    if (state.error && state.error !== app.lastError) logEvent(state.error, 'error', true);
    app.lastError = state.error || '';
  } catch (error) {
    if (!app.disconnected) logEvent(`连接中断：${error.message}`, 'error', true);
    app.disconnected = true;
    els.badge.textContent = '已断开'; els.badge.className = 'badge offline';
  } finally { app.pollBusy = false; }
}

els.estop.addEventListener('click', () => command('/api/estop', {}, '急停已触发'));
els.release.addEventListener('click', () => command('/api/estop', { release: true }, '急停已解除'));
els.center.addEventListener('click', () => command('/api/center', {}, '已发送一键回中位'));
els.torque.addEventListener('click', () => {
  const enable = els.torque.dataset.enable === 'true';
  command('/api/torque', { enable }, enable ? '已发送全部使能' : '已发送全部卸力');
});
els.trackBtn.addEventListener('click', () => {
  const enable = els.trackBtn.dataset.enable === 'true';
  command('/api/track', { enable }, enable ? '自动追球已开启（拖动滑条或按 Space 可随时接管）' : '自动追球已关闭');
});
els.speed.addEventListener('pointerdown', () => { app.speedDragging = true; });
els.speed.addEventListener('pointerup', () => { app.speedDragging = false; });
els.speed.addEventListener('pointercancel', () => { app.speedDragging = false; });
els.speed.addEventListener('input', () => {
  updateSpeedLabel();
  clearTimeout(app.speedTimer);
  app.speedTimer = setTimeout(() => command('/api/speed', { speed: Math.round(finite(els.speed.value)) }), 80);
});
els.speed.addEventListener('change', () => { app.speedDragging = false; clearTimeout(app.speedTimer); command('/api/speed', { speed: Math.round(finite(els.speed.value)) }); });
els.clearLog.addEventListener('click', () => els.log.replaceChildren());
document.addEventListener('keydown', event => {
  if (event.code === 'Space' && !event.repeat && !/INPUT|BUTTON|TEXTAREA/.test(event.target.tagName)) {
    event.preventDefault();
    command('/api/estop', {}, '空格键触发急停');
  }
});

logEvent('控制台初始化完成');
poll();
setInterval(poll, 140);
