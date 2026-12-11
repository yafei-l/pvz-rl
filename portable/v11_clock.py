"""Execute already planned native inputs against the engine battle clock."""

from .v11_expert import plant_action


def dispatch(engine, state, plan):
    """Apply one input at its absolute frame and return the engine observation and receipt."""
    frame = plan["planned_frame"]
    receipt = dict(plan, actual_frame=None,effect_frame=None,error_frames=None,reason=None)
    stage = state["board"]["stage"]
    while state["phase"]=="battle" and state["battle_tick"]<frame:
        state = engine.advance(min(frame-state["battle_tick"],20000))
        if state["stop"]!="limit":
            break
    if state["phase"]!="battle" or state["board"]["stage"]!=stage:
        receipt["reason"] = "battle phase changed"
        return state, receipt
    if state["battle_tick"]!=frame:
        receipt["reason"] = "not at planned frame"
        return state, receipt
    action = plan.get("action")
    if action is None:
        action = plant_action(state["board"], plan["seed"], plan["row"], plan["col"])
    if action is None:
        receipt["reason"] = "card, cost, cooldown or target is currently illegal"
        return state, receipt
    try:
        state = engine.act(action)
    except ValueError as exc:
        receipt["reason"] = str(exc)
        return state, receipt
    receipt.update(actual_frame=state["battle_tick"],error_frames=state["battle_tick"]-frame)
    return state, receipt
