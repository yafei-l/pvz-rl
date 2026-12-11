"""Tag V17.5 particle, plant, cursor and HUD pixels without changing play."""
def install(patch):
    patch("PvzRlV8Preset.inc", [("(sun != 2000 && sun != 3000 && sun != 5000 && sun != 9990)",
                                "(sun < 0 || sun > 9990)")], None)
    patch("PvzRlV171GL.inc", [("tag.source == 13; };",
                              "tag.source == 13 || tag.source >= 101; };")], None)
    board = []
    for native_type, name, key in (
        ("Plant", "aPlant", "mPlants"), ("Coin", "aCoin", "mCoins"),
        ("Projectile", "aProjectile", "mProjectiles"), ("GridItem", "aGridItem", "mGridItems"),
    ):
        reference = (f"\t\tcase RenderObjectType::RENDER_ITEM_{'GRID_ITEM' if native_type == 'GridItem' else native_type.upper()}:\n"
                     f"\t\t{{\n\t\t\t{native_type}* {name} = aRenderItem.m{native_type};")
        board.append((reference, reference +
                      f"\n            auto opticalTag = current;"
                      f"\n            if (active) opticalTag.actor = {key}.DataArrayGetID({name});"
                      "\n            Scope opticalScope(opticalTag);"))
    patch("Lawn/Board.cpp", board, None)
    patch("Lawn/GridItem.cpp", [
        ("void GridItem::DrawLadder(Graphics* g)\n{", """void GridItem::DrawLadder(Graphics* g)
{
    auto tag = PvzRl::V171::current;
    tag.source = 104;
    tag.actor = 1 + mGridY * 9 + mGridX;
    const PvzRl::V171::Scope opticalScope(tag);"""),
    ], "../PvzRlV171Render.h")
    patch("Lawn/CursorObject.cpp", [
        ("void CursorObject::Draw(Graphics* g)\n{", """void CursorObject::Draw(Graphics* g)
{
    using namespace PvzRl::V171;
    const int kind = mCursorType == CURSOR_TYPE_SHOVEL ? 101 :
        mCursorType == CURSOR_TYPE_COBCANNON_TARGET ? 102 :
        mCursorType == CURSOR_TYPE_PLANT_FROM_BANK ? 103 : -1;
    Scope opticalScope({static_cast<unsigned>(mSeedBankIndex + 1), kind, 0});"""),
    ], "../PvzRlV171Render.h")
    patch("Lawn/SeedPacket.cpp", [
        ("void SeedPacket::Draw(Graphics* g)\n{", """void SeedPacket::Draw(Graphics* g)
{
    const PvzRl::V171::Scope packet({static_cast<unsigned>(mIndex+1), 105, 0});"""),
        ("int aDarknessHeight = FloatRoundToInt(68.0f * thePercentDark) + 2;", """int aDarknessHeight = FloatRoundToInt(68.0f * thePercentDark) + 2;
        auto shadeTag = PvzRl::V171::current;
        shadeTag.source = shadeTag.source == 105 ? 106 : shadeTag.source;
        shadeTag.renderOrder = aDarknessHeight;
        const PvzRl::V171::Scope shade(shadeTag);"""),
        ("_Font* aTextFont = Sexy::FONT_PICO129;", """auto numberTag = PvzRl::V171::current;
        if (numberTag.source == 105 && aCostStr.find_first_not_of("0123456789") == std::string::npos)
        {
            numberTag.source = 107;
            numberTag.renderOrder = std::stoi(aCostStr);
        }
        const PvzRl::V171::Scope costScope(numberTag);
        _Font* aTextFont = Sexy::FONT_PICO129;"""),
        ("PvzpDrawString(g, aMoneyLabel, 34, 78,", """const PvzRl::V171::Scope money({0, 108, std::max(mBoard->mSunMoney, 0)});
        PvzpDrawString(g, aMoneyLabel, 34, 78,"""),
    ], "../PvzRlV171Render.h")
    patch("PvzRlV17Capture.inc", [
        ('    if (operation == "v17_layers")', '''    if (operation == "v17_rng")
    {
        const auto path = std::filesystem::u8path(Sexy::GetAppDataFolder()) / "v17.5-rng.txt";
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        file << PvzRl::V171::RandomState();
        return file ? nullptr : "Cannot save V17.5 RNG state";
    }
    if (operation == "v17_layers")'''),
    ], None)
