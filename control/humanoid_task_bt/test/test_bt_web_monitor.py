"""HTTP endpoint tests for scripts/bt_web_monitor.py (no ROS graph required)."""
import importlib.util
import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location('bt_web_monitor', PKG / 'scripts' / 'bt_web_monitor.py')
mon = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mon)

GOOD_XML = (PKG / 'config' / 'soccer_bt.xml').read_text(encoding='utf-8')


class FakeReload:
    def __init__(self):
        self.calls = 0
        self.result = (True, 'reloaded (fake)')

    def __call__(self):
        self.calls += 1
        return self.result


@pytest.fixture
def workbench(tmp_path):
    cfg = tmp_path / 'config'
    cfg.mkdir()
    xml_path = cfg / 'soccer_bt.xml'
    xml_path.write_text(GOOD_XML, encoding='utf-8')
    store = mon.SnapshotStore()
    reload_fn = FakeReload()
    server = mon.make_server('127.0.0.1', 0, store, mon.TreeFile(xml_path, cfg),
                             PKG / 'web_ui', reload_fn,
                             override_fn=lambda p: (True, f'override={bool(p.get("active"))}'))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_address[1]}'
    yield {'base': base, 'store': store, 'reload': reload_fn, 'xml_path': xml_path}
    server.shutdown()
    server.server_close()


def http(base, path, body=None, ctype='application/json', headers=None):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(base + path, data=data, method='POST' if data is not None else 'GET')
    if data is not None and ctype:
        req.add_header('Content-Type', ctype)
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            raw = r.read()
            return r.status, r.headers.get('Content-Type', ''), raw
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get('Content-Type', ''), e.read()


def jhttp(base, path, body=None, **kw):
    code, _, raw = http(base, path, body, **kw)
    return code, json.loads(raw)


def test_static_assets_served(workbench):
    for path, needle in (('/', b'<html'), ('/app.js', b'function'), ('/styles.css', b'{')):
        code, ctype, raw = http(workbench['base'], path)
        assert code == 200, path
        assert needle in raw, path
    code, _, _ = http(workbench['base'], '/../../etc/passwd')
    assert code == 404


def test_snapshot_disconnected_then_live(workbench):
    code, body = jhttp(workbench['base'], '/api/snapshot')
    assert code == 200
    assert body['connected'] is False
    assert body['snapshot'] is None
    assert 'server_time' in body

    snap = {'nodes': [{'uid': 1, 'parent_uid': -1, 'name': 'RootPriority',
                       'registration_name': 'ReactiveFallback', 'type': 'Control',
                       'status': 'RUNNING', 'children_uids': []}],
            'tick_us': 12.0, 'obs': {'ball_pos_std': None}}
    assert workbench['store'].update_snapshot(json.dumps(snap))
    assert workbench['store'].update_state(json.dumps({'high_level_state': 'search'}))
    assert not workbench['store'].update_snapshot('not json')
    assert not workbench['store'].update_snapshot(json.dumps({'no_nodes': 1}))
    # nlohmann never emits NaN, but be defensive: NaN must not break the JSON API.
    assert workbench['store'].update_state('{"tick_us": NaN}')

    code, body = jhttp(workbench['base'], '/api/snapshot')
    assert code == 200
    assert body['connected'] is True
    assert body['snapshot']['nodes'][0]['name'] == 'RootPriority'
    assert body['state']['tick_us'] is None


def test_get_xml(workbench):
    code, body = jhttp(workbench['base'], '/api/xml')
    assert code == 200
    assert body['ok'] is True
    assert body['xml'] == GOOD_XML
    assert body['path'] == str(workbench['xml_path'])
    assert body['writable'] is True


def test_apply_valid_xml_writes_backup_and_reloads(workbench):
    new_xml = GOOD_XML.replace('name="SearchLostBall"', 'name="SearchLostBallV2"')
    code, body = jhttp(workbench['base'], '/api/tree/apply', {'xml': new_xml})
    assert code == 200, body
    assert body['ok'] is True
    assert workbench['reload'].calls == 1
    assert workbench['xml_path'].read_text(encoding='utf-8') == new_xml
    bak = Path(str(workbench['xml_path']) + '.bak')
    assert bak.read_text(encoding='utf-8') == GOOD_XML


@pytest.mark.parametrize('bad_xml,needle', [
    ('<root BTCPP_format="4"><BehaviorTree ID="A"><Sequence>', 'parse error'),
    ('', 'empty'),
    ('<notroot BTCPP_format="4"/>', '<root>'),
    ('<root BTCPP_format="3"><BehaviorTree ID="A"><Sequence/></BehaviorTree></root>',
     'BTCPP_format'),
    ('<root BTCPP_format="4"><TreeNodesModel/></root>', 'BehaviorTree'),
    ('<!DOCTYPE x [<!ENTITY a "b">]><root BTCPP_format="4"/>', 'DOCTYPE'),
    (GOOD_XML.replace('name="SafetyBodyGuard"', 'name="Renamed"'), 'SafetyBodyGuard'),
    (GOOD_XML.replace('estop="{estop}"', 'estop="false"'), 'estop'),
])
def test_apply_rejects_bad_xml_without_touching_disk(workbench, bad_xml, needle):
    code, body = jhttp(workbench['base'], '/api/tree/apply', {'xml': bad_xml})
    assert code == 400
    assert body['ok'] is False
    assert needle in body['message']
    assert workbench['reload'].calls == 0
    assert workbench['xml_path'].read_text(encoding='utf-8') == GOOD_XML
    assert not Path(str(workbench['xml_path']) + '.bak').exists()


def test_apply_rejects_wrong_content_type_and_cross_origin(workbench):
    code, body = jhttp(workbench['base'], '/api/tree/apply',
                       json.dumps({'xml': GOOD_XML}).encode(), ctype='text/plain')
    assert code == 400 and 'Content-Type' in body['message']
    code, body = jhttp(workbench['base'], '/api/tree/apply', {'xml': GOOD_XML},
                       headers={'Origin': 'http://evil.example'})
    assert code == 403
    assert workbench['reload'].calls == 0


def test_apply_restores_file_when_cpp_reload_rejects(workbench):
    workbench['reload'].result = (False, 'XML rejected: unknown node')
    new_xml = GOOD_XML.replace('<CanDribble/>', '<NoSuchNode/>')
    code, body = jhttp(workbench['base'], '/api/tree/apply', {'xml': new_xml})
    assert code == 502
    assert body['ok'] is False
    assert 'restored' in body['message']
    assert workbench['xml_path'].read_text(encoding='utf-8') == GOOD_XML


def test_validate_and_reload_endpoints(workbench):
    code, body = jhttp(workbench['base'], '/api/tree/validate', {'xml': GOOD_XML})
    assert code == 200 and body['ok'] is True
    assert workbench['reload'].calls == 0
    code, body = jhttp(workbench['base'], '/api/tree/reload', b'{}')
    assert code == 200 and body['ok'] is True
    assert workbench['reload'].calls == 1


def test_tree_file_outside_config_dir_is_refused(tmp_path):
    other = tmp_path / 'elsewhere.xml'
    other.write_text(GOOD_XML, encoding='utf-8')
    tf = mon.TreeFile(other, tmp_path / 'config')
    ok, msg = tf.check_allowed()
    assert not ok and 'outside' in msg
    with pytest.raises(PermissionError):
        tf.write_with_backup(GOOD_XML)


def test_symlinked_tree_file_written_through_link(tmp_path):
    src = tmp_path / 'src' / 'soccer_bt.xml'
    src.parent.mkdir()
    src.write_text(GOOD_XML, encoding='utf-8')
    share = tmp_path / 'share' / 'config'
    share.mkdir(parents=True)
    link = share / 'soccer_bt.xml'
    link.symlink_to(src)
    tf = mon.TreeFile(link, share)
    tf.write_with_backup(GOOD_XML + '\n<!-- edited -->\n')
    assert link.is_symlink()
    assert src.read_text(encoding='utf-8').endswith('<!-- edited -->\n')
    shutil.rmtree(tmp_path / 'src')


def test_override_endpoint_accepts_json_and_rejects_invalid(workbench):
    code, body = jhttp(workbench['base'], '/api/test/override', {'active': True, 'ball_x': 1.2})
    assert code == 200 and body['ok'] is True and 'True' in body['message']
    code, body = jhttp(workbench['base'], '/api/test/override', ['not', 'an', 'object'])
    assert code == 400 and body['ok'] is False
