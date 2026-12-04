const el = id => document.getElementById(id);
const rows = el('motorRows');
const fmt = value => Number.isFinite(value) ? value.toFixed(3) : '—';
let motors = [];
let control = {};
let modeManager = {};
let estopReleased = false;
let submitting = false;
let reviewJoint = "";
let reviewAll = false;
let selectedJoint = '';
let transportLive = false;
let reviewAction = null;
let configSignature = '';
const configValue = value => value === null || value === undefined ? 'Not configured' :
  typeof value === 'object' ? JSON.stringify(value) : String(value);
function renderConfig(config) {
  const signature = JSON.stringify(config ?? null);
  if (signature === configSignature) return;
  configSignature = signature;
  const status = el('configStatus');
  status.classList.toggle('config-error', Boolean(config?.error));
  const loaded = config?.loaded_at ? new Date(config.loaded_at * 1000).toLocaleString() : 'never';
  status.textContent = !config?.path ? 'Configuration: no motor_config_file selected; showing discovered feedback only.' :
    `Config: ${config.path} · Check interval: ${config.reload_interval_s} s · Last loaded: ${loaded}` +
    (config.error ? ` · Reload failed: ${config.error}. ${config.parameters ? 'Showing last valid configuration.' : 'No valid configuration loaded.'}` : '');
  const params = config?.parameters;
  const motors = params?.motors ?? {};
  const fields = [...new Set(Object.values(motors).flatMap(motor => Object.keys(motor)))];
  const header = document.createElement('tr');
  for (const name of ['Joint', ...fields]) {
    const th = document.createElement('th'); th.scope = 'col'; th.textContent = name; header.append(th);
  }
  el('configHead').replaceChildren(header);
  el('configRows').replaceChildren(...Object.entries(motors).map(([name, cfg]) => {
    const tr = document.createElement('tr');
    [name, ...fields.map(field => configValue(cfg[field]))].forEach((value, index) => {
      const td = document.createElement('td'); td.textContent = value;
      if (index > 0 && cfg[fields[index - 1]] && typeof cfg[fields[index - 1]] === 'object') td.className = 'structured';
      tr.append(td);
    });
    return tr;
  }));
  const entries = [];
  function flatten(value, prefix) {
    if (value && typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length) {
      for (const [key, item] of Object.entries(value)) flatten(item, prefix ? `${prefix}.${key}` : key);
    } else entries.push([prefix, configValue(value)]);
  }
  for (const [key, value] of Object.entries(params ?? {})) if (key !== 'motors') flatten(value, key);
  el('parameterRows').replaceChildren(...entries.map(entry => {
    const tr = document.createElement('tr');
    for (const value of entry) { const td = document.createElement('td'); td.textContent = value; tr.append(td); }
    return tr;
  }));
}
const actions = {
  enable: {title: 'Enable', description: 'Enable the selected motors. Idle commands use zero gains and zero feedforward; this does not hold the robot upright.',
    steps: ['Require fresh feedback and healthy, released safety.', 'Submit enable through control_core.', 'Verify fresh enabled-state feedback before reporting completion.']},
  disable: {title: 'Disable', description: 'Disable the selected motors. Disabling during an active Home or zero operation interrupts it and disables its affected motors.',
    steps: ['Submit disable even when feedback is offline or estop is asserted.', 'Discard pending motion ownership.', 'Verify fresh disabled-state feedback; without feedback, the physical state stays unverified.']},
  home: {
    title: 'Home',
    description: 'Move the selected joint to its current coordinate zero (0 rad). This is physical motion; it does not redefine zero.',
    steps: ['control_core takes exclusive command ownership and pauses conflicting motion.',
      'Validate fresh feedback, calibration, limits and safety conditions.',
      'Generate a bounded trajectory from the measured position to current coordinate zero (0 rad).',
      'Verify arrival before reporting completion.']
  },
  zero: {
    title: 'Set mechanical zero',
    description: 'Set the current physical position as the motor encoder zero. This is not a move-to-zero command or a software-only offset.',
    steps: ['Pause all body motion owned by control_core and decelerate within configured limits.',
      'Confirm fresh feedback, supported firmware/mode and a settled motor before the zero write.',
      'Write the selected motor zero and verify fresh raw position feedback; an acknowledgement alone is insufficient.',
      'Rebind coordinate-dependent targets, offsets and limits; discard pre-zero commands.',
      'Resume previously authorized control only after verification. On failure, remain paused and report the reason.']
  },
  cancel: {title: 'Cancel operation', description: 'Cancel the tracked Home or Set Zero operation. All motors stay disabled.',
    steps: ['Submit CANCEL with the operation\'s own request ID (allowed with stale feedback or an asserted estop).',
      'If a zero write may already have been sent, zero_may_have_changed stays true and Set Zero Reset will be refused.']},
  reset: {title: 'Reset operation', description: 'Recover from a failed or cancelled Home or Set Zero. Motors stay disabled; enable again explicitly.',
    steps: ['Requires a released estop and a failed/cancelled operation.',
      'A Set Zero reset is refused while zero_may_have_changed is true.',
      'Pre-reset commands are discarded; fresh commands and explicit Enable are required.']},
  release: {title: 'Release gantry', description: 'Confirm the robot is grounded and ready for motion by calling /mode_manager/release.',
    steps: ['Requires a live, released safety estop and an active mode_manager service.',
      'Transitions humanoid_mode_manager from gantry to stand.',
      'Releases tracking_policy_node reference clock and allows task motion once in stand.']}
};
const zeroTerminal = ['failed', 'cancelled'];
const zeroActive = ['queued', 'decelerating', 'settling', 'waiting_backend', 'waiting_rebind', 'resuming'];
function zeroOp() { return control.recovery ?? control.zero ?? null; }
function canRecover(action) {
  const zero = zeroOp();
  if (!zero || !control.connected || !transportLive || submitting) return false;
  if (action === 'cancel') return zeroActive.includes(zero.stage_name);
  return zeroTerminal.includes(zero.stage_name) && zero.zero_may_have_changed === false && !control.busy;
}
function renderZero() {
  const zero = zeroOp();
  el('zeroStageBadge').textContent = zero ? zero.stage_name : 'none';
  el('zeroOpTarget').textContent = zero ? `${zero.joint_name} · ${zero.request_id}` : '—';
  el('zeroOpStage').textContent = zero ? `${zero.stage_name}${zero.stage == null ? '' : ` (${zero.stage})`}` : '—';
  el('zeroOpEpoch').textContent = zero?.calibration_epoch ?? '—';
  el('zeroOpChanged').textContent = zero?.zero_may_have_changed == null ? 'unknown' :
    zero.zero_may_have_changed ? 'YES · coordinate state unknown' : 'no';
  el('zeroOpMessage').textContent = zero ? `${zero.operation ?? 'zero'} · ${zero.message || '—'}` : 'No Home or Set Zero submitted from this UI.';
  el('zeroCancelButton').disabled = !canRecover('cancel');
  el('zeroResetButton').disabled = !canRecover('reset');
}
function canRelease() {
  return Boolean(transportLive && modeManager.connected && !modeManager.busy && !submitting && estopReleased);
}
function renderModeManager() {
  const mode = modeManager.mode ?? (modeManager.connected ? 'connected' : 'unavailable');
  const dry = modeManager.dry_run === true ? ' · dry-run' : '';
  el('modeBadge').textContent = `${mode}${dry}`;
  if (!modeManager.connected) {
    el('modeStatus').textContent = '/mode_manager/release service unavailable (mode_manager not running).';
  } else if (modeManager.result) {
    const r = modeManager.result;
    el('modeStatus').textContent = `Mode: ${mode}${modeManager.reason ? ` (${modeManager.reason})` : ''} · last release: ${r.state} (${r.message})`;
  } else {
    el('modeStatus').textContent = `Mode: ${mode}${modeManager.reason ? ` (${modeManager.reason})` : ''}${estopReleased ? ' · ready for operator release' : ' · requires released safety estop'}`;
  }
  el('releaseButton').disabled = !canRelease();
}
function selectedMotor() { return motors.find(m => m.joint_name === selectedJoint); }
function updateSelection() {
  const motor = selectedMotor();
  el('jointSelect').value = motor ? selectedJoint : '';
  el('jointIdentity').textContent = motor ?
    `${motor.can_interface ?? 'Unknown CAN'} · ID ${motor.motor_id ?? '—'} · ${motor.model ?? 'Unknown model'}` : 'No joint selected';
  el('jointPosition').textContent = fmt(motor?.position_rad);
  el('jointVelocity').textContent = fmt(motor?.velocity_radps);
  el('jointTorque').textContent = fmt(motor?.effort_nm);
  el('jointFreshness').textContent = !motor ? 'Unknown' : !transportLive ? 'UI disconnected' :
    motor.online ? `Live · ${fmt(motor.source_age_ms)} ms` : 'Offline / stale';
  // Selection opens a review; execution is a separate explicit request.
  el('enableButton').disabled = !motor || control.busy || submitting;
  el('disableButton').disabled = !motor || submitting;
  el('allEnableButton').disabled = !motors.length || control.busy || submitting;
  el('allDisableButton').disabled = !motors.length || submitting;
  el('homeButton').disabled = !motor;
  el('zeroButton').disabled = !motor;
  for (const row of rows.children) row.classList.toggle('selected', row.dataset.joint === selectedJoint);
  const allOnline = motors.length > 0 && motors.every(m => m.online);
  el('allHomeButton').disabled = !motors.length || control.busy || submitting;
  el('allZeroButton').disabled = !motors.length || control.busy || submitting;
  const disabling = reviewAction === 'disable';
  const recovery = ['cancel', 'reset'].includes(reviewAction);
  const releasing = reviewAction === 'release';
  const selectionValid = releasing ? true : recovery ? zeroOp()?.joint_name === reviewJoint :
    reviewAll ? motors.length > 0 : motor && selectedJoint === reviewJoint;
  const canSubmit = releasing ? canRelease() : (
    transportLive && control.connected && !submitting && selectionValid &&
    (recovery ? canRecover(reviewAction) :
      disabling || !control.busy && estopReleased && (reviewAll ? allOnline : motor?.online)) &&
    ['zero', 'home', 'enable', 'disable', 'cancel', 'reset'].includes(reviewAction));
  renderZero();
  renderModeManager();
  el('executeButton').disabled = !canSubmit;
  el('backendStatus').textContent = control.connected ? 'ROS control service connected; admission checks still apply.' : 'ROS control service unavailable';
  el('executionStatus').textContent = canSubmit ? (releasing ? 'Ready to call /mode_manager/release.' : 'Ready to request ROS admission. Acceptance is not completion.') :
    (releasing ? 'Requires connected /mode_manager/release service and a live, released safety estop.' :
      'Requires connected service, fresh feedback, released safety and no pending request.');
  if (reviewAction && !releasing) {
    el('reviewFeedback').textContent = `Current ROS feedback: position ${fmt(motor?.position_rad)} rad · velocity ${fmt(motor?.velocity_radps)} rad/s · ${reviewAll ? `${motors.filter(m => m.online).length}/${motors.length} motors online` : el('jointFreshness').textContent}. Backend verifies execution; failures stop the batch.`;
  } else if (releasing) {
    el('reviewFeedback').textContent = `Current mode: ${modeManager.mode ?? 'unknown'}${modeManager.dry_run === true ? ' (dry-run)' : ''} · estop: ${estopReleased ? 'released' : 'asserted/unknown'}.`;
  }
}
function selectJoint(name) { selectedJoint = name; updateSelection(); }
function reviewRecovery(action) {
  const zero = zeroOp();
  if (!zero) return;
  const config = actions[action];
  reviewAll = false; reviewAction = action; reviewJoint = zero.joint_name;
  el('reviewTitle').textContent = config.title;
  el('reviewJoint').textContent = `${zero.joint_name} · request ${zero.request_id} · stage ${zero.stage_name} · epoch ${zero.calibration_epoch ?? '—'}`;
  el('reviewDescription').textContent = config.description;
  el('reviewSteps').replaceChildren(...config.steps.map(step => {
    const item = document.createElement('li'); item.textContent = step; return item;
  }));
  el('actionStatus').textContent = `${config.title} reviewed for ${zero.joint_name}. No action sent.`;
  updateSelection();
  el('actionDialog').showModal();
}
function reviewRelease() {
  const config = actions.release;
  reviewAll = false; reviewAction = 'release'; reviewJoint = '*';
  el('reviewTitle').textContent = config.title;
  el('reviewJoint').textContent = `mode_manager · current mode: ${modeManager.mode ?? 'unknown'}`;
  el('reviewDescription').textContent = config.description;
  el('reviewSteps').replaceChildren(...config.steps.map(step => {
    const item = document.createElement('li'); item.textContent = step; return item;
  }));
  el('actionStatus').textContent = `${config.title} reviewed. No request sent.`;
  updateSelection();
  el('actionDialog').showModal();
}
function review(action, all = false) {
  const motor = selectedMotor();
  if (!all && !motor) return;
  reviewAll = all;
  reviewAction = action;
  reviewJoint = all ? '*' : motor.joint_name;
  const config = actions[action];
  el('reviewTitle').textContent = all ? `All motors · ${config.title}` : config.title;
  el('reviewJoint').textContent = all ? `${motors.length} motors · ${action === 'zero' ? 'sequential Set Zero; stop on first failure' : 'one core-owned operation; verify every motor'}` : `${motor.joint_name} · ${motor.can_interface ?? 'Unknown CAN'} · ID ${motor.motor_id ?? '—'}`;
  el('reviewDescription').textContent = config.description;
  el('reviewSteps').replaceChildren(...config.steps.map(step => {
    const item = document.createElement('li'); item.textContent = step; return item;
  }));
  el('actionStatus').textContent = `${config.title} reviewed for ${all ? 'all motors' : motor.joint_name}. No action sent.`;
  updateSelection();
  el('actionDialog').showModal();
}
el('executeButton').addEventListener('click', async () => {
  if (el('executeButton').disabled) return;
  submitting = true; updateSelection();
  try {
    const response = await fetch('/api/action', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({action: reviewAction, joint_name: reviewJoint})
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ?? `HTTP ${response.status}`);
    if (reviewAction === 'release') modeManager.busy = true; else control.busy = true;
    el('actionStatus').textContent = `${result.request_id} · ${result.state}: ${result.message}`;
    el('actionDialog').close();
  } catch (error) {
    el('actionStatus').textContent = `Request failed or outcome unknown: ${error.message}. Check ROS status before retrying.`;
  } finally { submitting = false; updateSelection(); }
});
el('jointSelect').addEventListener('change', event => selectJoint(event.target.value));
el('homeButton').addEventListener('click', () => review('home'));
el('zeroButton').addEventListener('click', () => review('zero'));
el('allHomeButton').addEventListener('click', () => review('home', true));
el('allZeroButton').addEventListener('click', () => review('zero', true));
el('zeroCancelButton').addEventListener('click', () => reviewRecovery('cancel'));
el('zeroResetButton').addEventListener('click', () => reviewRecovery('reset'));
el('releaseButton').addEventListener('click', () => reviewRelease());
for (const action of ['enable', 'disable']) {
  el(`${action}Button`).addEventListener('click', () => review(action));
  el(`all${action[0].toUpperCase()}${action.slice(1)}Button`).addEventListener('click', () => review(action, true));
}
el('actionDialog').addEventListener('close', () => { reviewAction = null; });
function render(data) {
  renderConfig(data.config);
  control = data.control ?? {};
  modeManager = data.mode_manager ?? {};
  estopReleased = data.estop === false;
  el('actionResults').replaceChildren(...(control.result?.results ?? []).map(result => {
    const item = document.createElement('li'); item.textContent = `${result.joint_name}: ${result.state} · ${result.message}`; return item;
  }));
  if (control.result) {
    const r = control.result;
    const stage = r.stage == null ? '' : ` · core stage ${r.stage}`;
    el('actionStatus').textContent = `${r.action ?? 'action'} ${r.request_id} · ${r.state}${stage} · ${r.completed ?? 0}/${r.total ?? 1} completed · ${r.current_joint ?? ''}: ${r.message}`;
  }
  motors = data.motors;
  transportLive = true;
  el('subtitle').textContent = `ROS_DOMAIN_ID=${data.domain_id} · ${data.source_topic}`;
  el('connectionText').textContent = data.connected ? 'Feedback live' : 'No fresh feedback';
  el('connection').classList.toggle('ok', data.connected);
  el('summary').textContent = `${motors.filter(m => m.online).length}/${motors.length} online · ${data.config?.parameters ? 'All configured motors' : 'Discovered motors'}`;
  const lastEstop = data.last_reported_estop == null ? 'unknown' : data.last_reported_estop ? 'asserted' : 'released';
  const supervisor = data.supervisor_online ?
    `online (diagnostic level ${data.supervisor_level}: ${data.supervisor_message})` : 'unknown / stale';
  el('safety').textContent = `Supervisor: ${supervisor} · Last reported estop: ${lastEstop} · ` +
    (data.estop == null ? 'Current estop: unknown' : data.estop ? 'Current estop: asserted' :
      'Current estop: released (not proof of motor enable)');
  // Preserve the selector DOM and keyboard focus across 10 Hz feedback updates.
  const names = motors.map(m => m.joint_name);
  const options = Array.from(el('jointSelect').options).slice(1).map(option => option.value);
  if (JSON.stringify(names) !== JSON.stringify(options)) {
    const placeholder = document.createElement('option'); placeholder.value = ''; placeholder.textContent = 'Select a joint…';
    el('jointSelect').replaceChildren(placeholder, ...names.map(name => {
      const option = document.createElement('option'); option.value = name; option.textContent = name; return option;
    }));
  }
  if (!selectedMotor()) selectedJoint = '';
  // Keep row buttons attached while values refresh, preserving keyboard focus.
  if (JSON.stringify(names) !== JSON.stringify(Array.from(rows.children).map(row => row.dataset.joint))) {
    rows.replaceChildren(...motors.map(m => {
      const tr = document.createElement('tr'); tr.dataset.joint = m.joint_name;
      const jointCell = document.createElement('td');
      const button = document.createElement('button'); button.className = 'joint-button'; button.textContent = m.joint_name;
      button.addEventListener('click', () => selectJoint(m.joint_name)); jointCell.append(button); tr.append(jointCell);
      for (let i = 0; i < 9; i++) tr.append(document.createElement('td'));
      return tr;
    }));
  }
  motors.forEach((m, index) => {
    const tr = rows.children[index];
    tr.className = m.online ? '' : 'offline';
    [m.can_interface ?? '—', m.motor_id ?? '—', m.model ?? '—', fmt(m.position_rad),
      fmt(m.velocity_radps), fmt(m.effort_nm), fmt(m.temperature_c),
      fmt(m.source_age_ms), m.online ? 'Live' : 'Offline / stale'].forEach((value, cellIndex) => {
      tr.children[cellIndex + 1].textContent = value;
    });
  });
  updateSelection();
}
async function poll() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 2000);
  try {
    const response = await fetch('/api/status', {cache: 'no-store', signal: controller.signal});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    render(await response.json());
  } catch (error) {
    transportLive = false;
    el('connectionText').textContent = `UI disconnected: ${error.message}`;
    el('connection').classList.remove('ok');
    el('safety').textContent = 'Safety status: unknown (UI disconnected)';
    el('configStatus').textContent = 'Configuration refresh unavailable (UI disconnected). Displayed configuration is cached.';
    el('configStatus').classList.add('config-error');
    configSignature = ''; // Restore configuration health after reconnecting, even if unchanged.
    for (const row of rows.children) {
      row.classList.add('offline'); row.lastElementChild.textContent = 'UI disconnected';
    }
    updateSelection();
  } finally {
    clearTimeout(timer); setTimeout(poll, 100);
  }
}
poll();
