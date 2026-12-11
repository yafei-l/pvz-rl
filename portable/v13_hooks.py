"""Export the committed native refresh timer on the dedicated V13 build."""


def install(source, patch):
    anchor = r'        << ",\"stage_end_countdown\":" << board.mNextSurvivalStageCounter'
    patch("PvzRlPool.inc", [(anchor, anchor + r'''
        << ",\"refresh_countdown\":" <<
            (!acting || board.mCurrentWave >= board.mNumWaves ? 0 :
             board.mHugeWaveCountDown > 0 ? board.mHugeWaveCountDown :
             !board.IsFlagWave(board.mCurrentWave) && board.mZombieCountDown > 0 &&
             board.mZombieCountDown <= 200 ? board.mZombieCountDown : 0)
        << ",\"flag_warning\":" << JsonBool(board.mHugeWaveCountDown > 0)''')], None)
