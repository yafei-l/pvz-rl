"""Mechanism intervals keyed by their exact observable endpoints."""
from dataclasses import dataclass


PORTABLE = "portable-0.3.0-v14-r1"
STEAM = "steam-goty-1.2.0.1096"


@dataclass(frozen=True)
class Reference:
    family: str
    start: str
    end: str
    duration_cs: tuple[int, int]
    source: str


REFERENCES = {
    "cob_reload": Reference("cob", "fire_command_applied", "same_cannon_ready",
                            (3475, 3475), "Plant.cpp:UpdateCobCannon/UpdateShooter; native ready transition"),
    "cob_fire_to_impact": Reference("cob", "fire_command_applied", "linked_impact",
                                    (372, 377), "Projectile.cpp:UpdateLobMotion; native land and water impacts"),
    "cob_projectile_to_impact": Reference("cob", "projectile_created", "linked_impact",
                                          (167, 172), "Projectile.cpp:UpdateLobMotion; native land and water impacts"),
    "card_750": Reference("seed_packet", "packet_consumed", "same_packet_refresh_complete",
                          (751, 751), "Plant.cpp:gPlantDefs; SeedPacket.cpp:Update/WasPlanted"),
    "card_3000": Reference("seed_packet", "packet_consumed", "same_packet_refresh_complete",
                           (3001, 3001), "Plant.cpp:gPlantDefs; SeedPacket.cpp:Update/WasPlanted"),
    "card_5000": Reference("seed_packet", "packet_consumed", "same_packet_refresh_complete",
                           (5001, 5001), "Plant.cpp:gPlantDefs; SeedPacket.cpp:Update/WasPlanted"),
    "potato_rise": Reference("potato", "normal_plant_placement", "start_of_rise",
                             (1500, 1500), "Plant.cpp:PlantInitialize/UpdatePotato"),
    "potato_armed": Reference("potato", "normal_plant_placement", "armed_after_rise",
                               (1606, 1606), "Plant.cpp:UpdatePotato; native state 16"),
    "coffee_activation": Reference("coffee", "coffee_placed", "coffee_crumble_begins",
                                   (99, 100), "Plant.cpp:PlantInitialize/DoSpecial; native activation"),
    "coffee_wake": Reference("coffee", "coffee_placed", "same_host_awake",
                             (199, 200), "Plant.cpp:PlantInitialize/Update/DoSpecial"),
    "ice_effect": Reference("ice", "same_ice_shroom_awake", "ice_trap_trigger",
                            (98, 100), "Plant.cpp:UpdateIceShroom/Update/IceZombies; native activation"),
    "cherry_effect": Reference("instant_bomb", "cherry_placed", "cherry_detonates",
                               (99, 100), "Plant.cpp:PlantInitialize/Update/DoSpecial; native activation"),
}

SLOW_3000 = {3, 4, 12, 17, 19, 23, 24, 25, 30, 38}
SLOW_5000 = {2, 14, 15, 20, *range(40, 48)}


def card_reference(plant):
    if type(plant) is not int or not 0 <= plant < 48:
        return None
    if plant in SLOW_3000:
        return "card_3000"
    if plant in SLOW_5000:
        return "card_5000"
    return "card_750"


def get_reference(profile, name):
    # Original-version parameters remain ineligible until verified separately.
    return REFERENCES.get(name) if profile == PORTABLE else None
