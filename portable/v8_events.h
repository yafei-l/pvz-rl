// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

#include "PvzRlSettings.h"
#include <algorithm>
#include <unordered_map>

namespace PvzRl::V8
{
inline const bool enabled = Controlled() && std::getenv("PVZ_RL_V8_EVENTS");
inline const bool detailed = enabled && std::string_view(std::getenv("PVZ_RL_V8_EVENTS")) == "full";
struct Source
{
    const char* kind = "unknown";
    unsigned id = 0;
    int type = -1;
    unsigned projectile = 0;
};
inline Source source;
struct Scope
{
    Source previous = source;
    explicit Scope(Source next) { if (enabled) source = next; }
    ~Scope() { if (enabled) source = previous; }
};
struct Event
{
    std::uint64_t tick;
    const char* kind;
    unsigned id;
    int type, row, col, before, after, amount;
    Source origin;
};
inline std::vector<Event> events;
inline unsigned dropped = 0;
inline unsigned genericZombieHits = 0, genericPlantHits = 0;
inline std::uint64_t genericZombieDamage = 0, genericPlantDamage = 0;
inline std::unordered_map<unsigned, Source> projectiles;
inline std::unordered_map<unsigned, Source> fatalPlantHits;

inline void Emit(const char* kind, unsigned id, int type, int row, int col,
                 int before = 0, int after = 0, int amount = 0)
{
    if (!enabled) return;
    if (!detailed)
    {
        const std::string_view category(kind);
        if (category == "zombie_damage" && !(source.projectile && source.type == 47))
        {
            ++genericZombieHits;
            genericZombieDamage += std::max(0, amount);
            return;
        }
        if (category == "plant_damage" && type != 30)
        {
            ++genericPlantHits;
            genericPlantDamage += std::max(0, amount);
            return;
        }
    }
    if (events.size() >= 32768) { ++dropped; return; }
    events.push_back({battleFrames, kind, id, type, row, col, before, after, amount, source});
}

template<class P> Source PlantSource(P& plant, const char* kind = "plant")
{
    if (!enabled || !plant.mBoard) return {};
    return {kind, plant.mBoard->mPlants.DataArrayGetID(&plant), static_cast<int>(plant.mSeedType)};
}

template<class Z> Source ZombieSource(Z& zombie, const char* kind = "zombie")
{
    if (!enabled || !zombie.mBoard) return {};
    return {kind, zombie.mBoard->mZombies.DataArrayGetID(&zombie), static_cast<int>(zombie.mZombieType)};
}

template<class P> void PlantEvent(const char* kind, P& plant, int before, int after, int amount = 0)
{
    if (!enabled || !plant.mBoard) return;
    Emit(kind, plant.mBoard->mPlants.DataArrayGetID(&plant), static_cast<int>(plant.mSeedType),
         plant.mRow, plant.mPlantCol, before, after, amount);
}

template<class Z> int Health(const Z& zombie)
{
    return std::max(0, zombie.mBodyHealth) + std::max(0, zombie.mHelmHealth) +
           std::max(0, zombie.mShieldHealth) + std::max(0, zombie.mFlyingHealth);
}

template<class Z> void ZombieEvent(const char* kind, Z& zombie, int before, int after)
{
    if (!enabled || !zombie.mBoard) return;
    Emit(kind, zombie.mBoard->mZombies.DataArrayGetID(&zombie), static_cast<int>(zombie.mZombieType),
         zombie.mRow, -1, before, after, std::max(0, before - after));
}

template<class P> void PlantDamage(P& plant, int before)
{
    if (!enabled) return;
    PlantEvent("plant_damage", plant, before, plant.mPlantHealth,
               std::max(0, before - std::max(0, plant.mPlantHealth)));
    if (before >= 0 && plant.mPlantHealth < 0 && plant.mBoard)
        fatalPlantHits[plant.mBoard->mPlants.DataArrayGetID(&plant)] = source;
}

template<class Z> struct Damage
{
    Z& target;
    int before = enabled ? Health(target) : 0;
    bool alive = enabled && !target.IsDeadOrDying();
    ~Damage()
    {
        if (enabled && Health(target) != before)
            ZombieEvent("zombie_damage", target, before, Health(target));
        if (alive && target.IsDeadOrDying())
            ZombieEvent("zombie_death", target, Health(target), Health(target));
    }
};

inline bool FirstAid() { return Controlled() && std::getenv("PVZ_RL_V8_FIRST_AID"); }
inline bool PresetEnabled()
{
    return Controlled() && std::getenv("PVZ_RL_V8_PRESET");
}
}
