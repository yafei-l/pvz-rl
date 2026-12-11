// SPDX-License-Identifier: LGPL-3.0-or-later
namespace
{
void V8EventReply(std::ostream& out)
{
    if (!PvzRl::V8::enabled) return;
    out << ",\"event_totals\":["
        << PvzRl::V8::genericZombieHits << ',' << PvzRl::V8::genericZombieDamage << ','
        << PvzRl::V8::genericPlantHits << ',' << PvzRl::V8::genericPlantDamage << ']';
    PvzRl::V8::genericZombieHits = PvzRl::V8::genericPlantHits = 0;
    PvzRl::V8::genericZombieDamage = PvzRl::V8::genericPlantDamage = 0;
    out << ",\"event_drops\":" << PvzRl::V8::dropped << ",\"events\":[";
    const char* separator = "";
    for (const auto& e : PvzRl::V8::events)
    {
        out << separator << '[' << e.tick << ",\"" << e.kind << "\"," << e.id << ',' << e.type << ','
            << e.row << ',' << e.col << ',' << e.before << ',' << e.after << ',' << e.amount
            << ",\"" << e.origin.kind << "\"," << e.origin.id << ',' << e.origin.type << ',' << e.origin.projectile << ']';
        separator = ",";
    }
    out << ']';
    PvzRl::V8::events.clear();
    PvzRl::V8::dropped = 0;
}

const char* V8Preset(LawnApp& app, std::istringstream& input)
{
    static bool used = false;
    int sun, count, pressure;
    if (!PvzRl::V8::PresetEnabled() || used || !app.mBoard || !PoolCanAct(*app.mBoard) ||
        PvzRl::battleFrames > 1 || !(input >> sun >> count >> pressure) ||
        (pressure != 0 && pressure != 1) ||
        (sun != 2000 && sun != 5000) || count < 1 || count > 200)
        return "V8 presets require a dedicated fresh specialty session";
    auto& board = *app.mBoard;
    if (board.GetSurvivalFlagsCompleted() != 0 || board.mPlants.mSize)
        return "Unexpected preset initial state";
    used = true;
    auto& packet = board.mSeedBank->mSeedPackets[9];
    const auto old = packet;
    for (int i = 0; i < count; ++i)
    {
        int seed, row, col, awake;
        if (!(input >> seed) || seed < 0 || seed >= SEED_IMITATER || !ReadPoolCell(input, row, col) ||
                !(input >> awake) || (awake != 0 && awake != 1) ||
                board.CanPlantAt(col, row, static_cast<SeedType>(seed)) != PLANTING_OK)
            return "Illegal V8 setup plant";
        packet.SetPacketType(static_cast<SeedType>(seed), SEED_NONE);
        packet.mRefreshing = false;
        packet.Activate();
        board.mSunMoney = 9990;
        std::istringstream plant("9 " + std::to_string(row) + " " + std::to_string(col));
        if (const auto* error = PvzRlPoolInput(app, "plant", plant))
            return error;
        if (awake)
        {
            auto* p = board.GetTopPlantAt(col, row, PlantPriority::TOPPLANT_ONLY_NORMAL_POSITION);
            if (p && p->mSeedType == seed) p->SetSleeping(false);
        }
    }
    packet = old;
    board.mSunMoney = sun;
    if (pressure)
    {
        constexpr ZombieType types[] = {ZOMBIE_REDEYE_GARGANTUAR, ZOMBIE_ZAMBONI, ZOMBIE_DOLPHIN_RIDER,
                                        ZOMBIE_SNORKEL, ZOMBIE_JACK_IN_THE_BOX, ZOMBIE_DIGGER};
        for (int row = 0; row < 6; ++row)
            for (const int x : {680, 820})
            {
                auto* zombie = board.AddZombieInRow(types[row], row, Zombie::ZOMBIE_WAVE_DEBUG);
                if (!zombie) return "Could not initialize mixed pressure";
                zombie->mPosX = x;
                zombie->mX = x;
            }
    }
    return nullptr;
}
}
