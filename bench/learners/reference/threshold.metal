// Diagnostic inserted just after the original action write. The extra
// arena region is separate from every real and padded lane's action tape.
                if (Eval) {
                    device uint* wanted = (device uint*)(tape+p.physical*lanes*forwardSpec(p).limit);
                    if (uint(l)==wanted[0] && uint(env)==wanted[1] && uint(t)==wanted[2]) {
                        device float* out = (device float*)(wanted+4);
                        out[0] = u;
                        out[1] = float(action);
                        for (int j=0; j<D; ++j) out[2+j] = float(act[row*D+j]);
                        for (int j=0; j<H; ++j)
                            out[2+D+j] = float(hiddenTiles[((N-1)&1)*16*H+tid*H+j]);
                        float prefix = 0.f;
                        for (int j=0; j<A; ++j) {
                            prefix += d.prob[j];
                            out[2+D+H+j] = head[j];
                            out[2+D+H+A+j] = d.prob[j];
                            out[2+D+H+2*A+j] = prefix;
                        }
                        wanted[3] = 1u;
                    }
                }
