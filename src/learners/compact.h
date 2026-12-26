// The 40 relative-encoder channels that a FourRooms board can fill.
//
// The other 56 are always zero: mission arguments, objects that this game
// does not have, and padding. Inputs and the working copy of the first
// layer store only these columns, in their original order, so every sum
// adds the same numbers in the same order. Saved weights, gradients and
// optimizer state keep all 96 columns.
// bench/learners/tests/compact.py compares both ways byte for byte.
#pragma once

namespace learners {
enum { LiveInputs = 40, LiveTileRows = 16, LiveTileColumns = 40 };

// 0..3 direction, 4..5 position, 6..30 the 5x5 patch, 31..33 the front
// cell (empty, wall, goal), 34..39 the way to the goal.
inline int liveColumn(int slot) {
    return slot < 4 ? slot : slot < 6 ? slot+5 : slot < 31 ? slot+6 :
           slot < 33 ? slot+7 : slot == 33 ? 45 : slot+14;
}
// The stored column of an encoder channel, or -1 when it is always zero.
inline int liveSlot(int column) {
    if (column < 4) return column;
    if (column == 9 || column == 10) return column-5;
    if (column >= 12 && column <= 36) return column-6;
    if (column == 38 || column == 39) return column-7;
    if (column == 45) return 33;
    return column >= 48 && column <= 53 ? column-14 : -1;
}
} // namespace learners
