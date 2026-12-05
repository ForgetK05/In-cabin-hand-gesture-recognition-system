"""Tests for DeviceRegistry (AC, Light, Call, Media, Scenes) and IoT Adapters."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from hand_smart.config.schema import (
    AdaptersConfig,
    HomeAssistantAdapterConfig,
    HttpWebhookAdapterConfig,
    MqttAdapterConfig,
    SimulatedAdapterConfig,
)
from hand_smart.devices import (
    ActionEvent,
    AdapterDispatcher,
    DeviceRegistry,
    HomeAssistantAdapter,
    HttpWebhookAdapter,
    MqttAdapter,
    SimulatedAdapter,
)
from hand_smart.rules import SmartAction


def test_device_registry_transitions_and_scenes():
    reg = DeviceRegistry(call_end_reset_sec=3.0, strict_call_context=True)

    # AC power & temperature bounds
    reg.execute_action(SmartAction.AC_ON.value, now=1.0)
    assert reg.ac_on is True
    for _ in range(10):
        reg.execute_action(SmartAction.AC_TEMP_UP.value, now=1.1)
    assert reg.ac_temp == 30
    for _ in range(20):
        reg.execute_action(SmartAction.AC_TEMP_DOWN.value, now=1.2)
    assert reg.ac_temp == 16

    # Light brightness bounds
    reg.execute_action(SmartAction.LIGHT_ON.value, now=2.0)
    assert reg.light_on is True
    for _ in range(5):
        reg.execute_action(SmartAction.LIGHT_BRIGHTNESS_UP.value, now=2.1)
    assert reg.light_brightness == 100

    # Strict call context rejects CALL_ACCEPT when IDLE
    blocked = reg.execute_action(SmartAction.CALL_ACCEPT.value, now=3.0)
    assert blocked.executed is False

    reg.trigger_incoming_call(now=4.0)
    assert reg.call_state == "INCOMING"
    ok_acc = reg.execute_action(SmartAction.CALL_ACCEPT.value, now=4.5)
    assert ok_acc.executed is True
    assert reg.call_state == "IN_CALL"

    reg.execute_action(SmartAction.CALL_REJECT.value, now=5.0)
    assert reg.call_state == "ENDED"
    reg.tick(now=8.5)
    assert reg.call_state == "IDLE"

    # Scenes
    reg.execute_action(SmartAction.SCENE_RELAX.value, now=9.0)
    assert reg.light_on is True and reg.light_brightness == 30
    assert reg.ac_on is True and reg.ac_temp == 26
    assert reg.media_playing is True

    reg.execute_action(SmartAction.SCENE_ALL_OFF.value, now=10.0)
    assert reg.light_on is False and reg.ac_on is False and reg.media_playing is False


def test_adapters_and_dispatcher():
    ev = ActionEvent(
        event_id=1,
        action="LIGHT_ON",
        device="ĐÈN",
        gesture="palm",
        source="gesture",
        timestamp=1.0,
        device_state={"light": {"on": True}},
    )

    sim = SimulatedAdapter(enabled=True)
    res_sim = sim.dispatch(ev)
    assert res_sim.ok is True
    assert len(sim.history) == 1

    # Mock HTTP Webhook
    wh_cfg = HttpWebhookAdapterConfig(
        enabled=True,
        endpoints={"LIGHT_ON": {"url": "http://esp32.local/light/on", "method": "POST"}},
    )
    wh = HttpWebhookAdapter(wh_cfg)
    mock_resp = MagicMock(status_code=200)
    mock_resp.raise_for_status.return_value = None
    with patch.object(wh._session, "request", return_value=mock_resp) as req_mock:
        res_wh = wh.dispatch(ev)
        assert res_wh.ok is True
        assert req_mock.called

    # Mock Home Assistant
    ha_cfg = HomeAssistantAdapterConfig(
        enabled=True,
        url="http://ha.local:8123",
        token="secret",
        service_map={"LIGHT_ON": {"domain": "light", "service": "turn_on", "data": {"entity_id": "light.living"}}},
    )
    ha = HomeAssistantAdapter(ha_cfg)
    with patch.object(ha._session, "post", return_value=mock_resp) as post_mock:
        res_ha = ha.dispatch(ev)
        assert res_ha.ok is True
        assert post_mock.called

    # MQTT fallback without paho-mqtt installed
    mqtt = MqttAdapter(MqttAdapterConfig(enabled=True, broker="127.0.0.1"))
    res_mqtt = mqtt.dispatch(ev)
    assert res_mqtt.ok is False

    # Dispatcher sync check
    disp = AdapterDispatcher(AdaptersConfig(simulated=SimulatedAdapterConfig(enabled=True)))
    results = disp.dispatch_sync(ev)
    disp.shutdown()
    assert len(results) == 1
    assert results[0].ok is True
