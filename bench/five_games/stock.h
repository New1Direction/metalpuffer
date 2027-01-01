#ifndef FIVE_GAMES_STOCK_H
#define FIVE_GAMES_STOCK_H

/* One recurrent state per agent. Load the pinned BF16 trainer's FP32 .bin. */
typedef struct Stock Stock;
Stock *stock_load(const char *path, int obs, int actions, int continuous,
                  int asteroids, int hidden, int layers);
void stock_reset(Stock *policy);
/* Writes one argmax index or the four Drone means. Returns zero on failure. */
int stock_step(Stock *policy, const float *obs, float *actions);
void stock_free(Stock *policy);

#endif
