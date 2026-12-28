// 持ち方と動かし方を、ばらつきの中で何万回も試すための速い版（MuJoCo の C ライブラリを直接呼ぶ）。
// 流れ：置き台のピンセットをつかむ → 豆を1粒ずつ運ぶ → 手の中でずれたら置き台に戻して持ち直す。仮止めは一度も使わない。
// gcc -O3 -march=native -fopenmp -shared -fPIC fast.c -o fast.so -I<mujoco>/include -L<mujoco> -l:libmujoco.so.X
#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>
#define NB 256
#define NWP 10
#define MAXB 64
typedef double V3[3];
// ---- 乱数 ----
typedef struct { uint64_t s; } Rng;
static double u01(Rng *r) { r->s ^= r->s << 13; r->s ^= r->s >> 7; r->s ^= r->s << 17; return (r->s >> 11) * (1.0 / 9007199254740992.0); }
static double uni(Rng *r, double a, double b) { return a + (b - a) * u01(r); }
static double nrm(Rng *r) { double a = u01(r) + 1e-300, b = u01(r); return sqrt(-2 * log(a)) * cos(6.283185307 * b); }
static Rng seed_(uint64_t a) { Rng r = {a * 0x9E3779B97F4A7C15ULL + 0x1234567ULL}; for (int i = 0; i < 12; i++) u01(&r); return r; }
// ---- 小さな計算 ----
static double clip(double x, double a, double b) { return x < a ? a : x > b ? b : x; }
static double sm(double x) { x = clip(x, 0, 1); return x * x * x * (x * (x * 6 - 15) + 10); }
static void cross(const double *a, const double *b, double *c) { double x = a[1]*b[2]-a[2]*b[1], y = a[2]*b[0]-a[0]*b[2], z = a[0]*b[1]-a[1]*b[0]; c[0]=x; c[1]=y; c[2]=z; }
static double dot(const double *a, const double *b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static double norm_(double *a) { double n = sqrt(dot(a, a)); if (n > 1e-12) for (int i = 0; i < 3; i++) a[i] /= n; return n; }
static void mv(const double *R, const double *v, double *o) { double t[3]; for (int i = 0; i < 3; i++) t[i] = R[3*i]*v[0]+R[3*i+1]*v[1]+R[3*i+2]*v[2]; memcpy(o, t, 24); }
static void mtv(const double *R, const double *v, double *o) { double t[3]; for (int i = 0; i < 3; i++) t[i] = R[i]*v[0]+R[3+i]*v[1]+R[6+i]*v[2]; memcpy(o, t, 24); }
static void frame(const double *u0, const double *c0, double *R) { V3 u, c, w; memcpy(u, u0, 24); norm_(u); double d = dot(c0, u); for (int i = 0; i < 3; i++) c[i] = c0[i] - d * u[i]; norm_(c); cross(u, c, w); for (int i = 0; i < 3; i++) { R[3*i] = u[i]; R[3*i+1] = c[i]; R[3*i+2] = w[i]; } }
static void slerp(const double *a, const double *b, double s, double *o) { double d = 0, n = 0, t[4]; for (int i = 0; i < 4; i++) d += a[i]*b[i]; double g = d < 0 ? -1 : 1; for (int i = 0; i < 4; i++) { t[i] = a[i]*(1-s) + g*b[i]*s; n += t[i]*t[i]; } n = sqrt(n); for (int i = 0; i < 4; i++) o[i] = t[i]/n; }
// 先が tilt 度下を向き、開く向きが水平になる手の向き
static void world_R(const double *Rt, double sg, double h, double tilt, double *R) {
  double c = cos(tilt * M_PI / 180), s = sin(tilt * M_PI / 180); V3 U = {c*cos(h), c*sin(h), -s}, C = {-sg*sin(h), sg*cos(h), 0}, W; cross(U, C, W);
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) R[3*i+j] = U[i]*Rt[3*j] + C[i]*Rt[3*j+1] + W[i]*Rt[3*j+2]; }
// 引数で渡す定数
typedef struct { double L, ang, top, table, rest, w2, plate_r, heading0; double plate[2][2]; double lo[6], hi[6]; int qt, qh, qm[6], hk, ba, es, nbean, qb[MAXB], nbc; int pad, bb, vb; } Env;
typedef struct { double q[6], rear[3], Rt[9], S[4], sg, k, dt, df, sqf, sqt, tilt, gs; } Grip;       // 30個
typedef struct { double gap_open, lead, ff, regrasp, drift, T, creep, press, touch, adapt, turn, span, squeeze, settle, omax, wrot, wang, topen, recenter, over, retry; } Ctl;   // 21個
typedef struct { double mu, kp, k, da, ta, jit, df, tf, dv, gn, tn, push, lead; } Real;            // 13個
static void tips(const Env *E, const double *q, double *A, double *B, double *O) {      // 手の座標で見た、2本の腕の先と後ろの端
  double Rh[9], Rt[9], qq[4]; memcpy(qq, q+3, 32); mju_normalize4(qq); mju_quat2Mat(Rh, qq); memcpy(qq, q+E->qt+3, 32); mju_normalize4(qq); mju_quat2Mat(Rt, qq);
  double a[2] = {E->ang, -E->ang + q[E->qh]}; double *o[2] = {A, B};
  for (int k = 0; k < 2; k++) { V3 v = {cos(a[k])*E->L, sin(a[k])*E->L, 0}, w; mv(Rt, v, w); for (int i = 0; i < 3; i++) w[i] += q[E->qt+i] - q[i]; mtv(Rh, w, o[k]); }
  V3 w; for (int i = 0; i < 3; i++) w[i] = q[E->qt+i] - q[i]; mtv(Rh, w, O); }
typedef struct { double Rt[9]; V3 tcp, dv; double gap; } Sense;
static void sense(const Env *E, const double *q, Sense *s) { V3 A, B, O, m, u, c; tips(E, q, A, B, O); double g = 0; for (int i = 0; i < 3; i++) { c[i] = A[i]-B[i]; m[i] = (A[i]+B[i])/2; u[i] = m[i]-O[i]; g += c[i]*c[i]; } g = sqrt(g);
  if (g <= .003) for (int i = 0; i < 3; i++) c[i] = s->Rt[3*i+1]; frame(u, c, s->Rt); double f = clip(1 - .0085 / fmax(g, .009), 0, 1); for (int i = 0; i < 3; i++) s->tcp[i] = m[i] + s->dv[i]*f; s->gap = g*1000; }
static void pose(const Sense *s, const Grip *G, double x, double y, double z, double h, double *p, double *q) { double R[9]; V3 r; world_R(s->Rt, G->sg, h, G->tilt, R); mv(R, s->tcp, r); p[0] = x-r[0]; p[1] = y-r[1]; p[2] = z-r[2]; mju_mat2Quat(q, R); }
static double bean_yaw(const double *q) { double R[9], qq[4]; memcpy(qq, q, 32); mju_normalize4(qq); mju_quat2Mat(R, qq); return atan2(R[3], R[0]); }

static void put_bean(const Env *E, double *q, int b, Rng *r) {                          // 皿1の空いている所へ、ばらばらの向きで置く
  double *x = q+E->qb[b], y = uni(r, 0, 6.28); for (int k = 0; k < 60; k++) { double rr = .064*sqrt(u01(r)), a = uni(r, 0, 6.2832); x[0] = E->plate[0][0]+rr*cos(a); x[1] = E->plate[0][1]+rr*sin(a); int ok = 1; for (int j = 0; j < E->nbean && ok; j++) if (j != b) { double *z = q+E->qb[j]; if (hypot(z[0]-x[0], z[1]-x[1]) < .0135) ok = 0; } if (ok) break; }
  x[2] = E->top+.0045; x[3] = cos(y/2); x[4] = x[5] = 0; x[6] = sin(y/2); }
static int choose(const mjModel *m, const Env *E, const double *q, double H, double span, const double *ban, double wang_, double wrot, double hcur, Rng *r, double *bh) {   // 向きが合い、隣とのすき間がある豆
  double best = -1e9; int bi = 0; for (int b = 0; b < E->nbean; b++) { const double *x = q+E->qb[b]; double ex = hypot(x[0]-E->plate[0][0], x[1]-E->plate[0][1]); if (ex > E->plate_r-.003) continue; double yw = bean_yaw(x+3) + nrm(r)*5*M_PI/180, edge = fmax(0, ex-.055);
    int nb = 0, id[MAXB]; for (int j = 0; j < E->nbean; j++) if (j != b) { const double *z = q+E->qb[j]; if (hypot(z[0]-x[0], z[1]-x[1]) < .035) id[nb++] = j; }
    for (int k = -(int)(span/5); k <= (int)(span/5); k++) { double h = H + k*5*M_PI/180, mm = fabs(remainder(yw-h, M_PI))*180/M_PI; if (mm > 40) continue; double sc0 = 3 - wang_*mm - wrot*fabs(remainder(h-hcur, 2*M_PI))*180/M_PI - edge*300 - 2*ban[b] + uni(r, 0, .2); if (sc0 <= best) continue; double d = 3, nx = -sin(h), ny = cos(h), off = .0065 + .0008;
      for (int j = 0; j < nb && d > -9; j++) { const double *z = q+E->qb[id[j]]; double yj = bean_yaw(z+3), ux = cos(yj), uy = sin(yj); const mjtNum *g = m->geom_size + 3*m->body_geomadr[m->jnt_bodyid[0]*0 + E->bb + id[j]]; for (int s = -1; s < 2; s += 2) { double vx = z[0]-x[0]-s*nx*off, vy = z[1]-x[1]-s*ny*off, a = vx*ux+vy*uy, c = -vx*uy+vy*ux, l = hypot(a, c)+1e-9, rad = 1/sqrt((a/l/g[0])*(a/l/g[0]) + (c/l/g[1])*(c/l/g[1])); d = fmin(d, (l-rad-.0008)*1000); } }
      double sc = sc0 - 3 + d; if (sc > best) { best = sc; bi = b; *bh = h; } } }
  if (best < -1e8) *bh = H; return bi; }
// 1回ぶん。out: 0 持てていた秒 1 運べた粒 2 空振り 3 落とした粒 4 持ち直し 5 つかめたか 6 先端のずれ(mm,最後) 7 1粒ごとのずれの平均(mm) 8 開いたときの開きの誤差 9 周回数
static void run(const mjModel *m0, mjModel *m, mjData *d, const Env *E, const Grip *G, const Ctl *C, const Real *R, uint64_t seed, double secs, double *out, double *rec, int nrec) {
  Rng r = seed_(seed); double dt = m->opt.timestep; int n = (int)(secs / dt), nq = m->nq; memset(out, 0, 10 * sizeof(double));
  mju_copy(m->geom_friction, m0->geom_friction, 3*m->ngeom); for (int g = 0; g < E->nbc; g++) m->geom_friction[3*(E->pad + g)] = R->mu;
  m->jnt_stiffness[E->hk] = G->k * R->k; for (int a = 0; a < 6; a++) { m->actuator_gainprm[mjNGAIN*a] = m0->actuator_gainprm[mjNGAIN*a]*R->kp; m->actuator_biasprm[mjNBIAS*a+1] = m0->actuator_biasprm[mjNBIAS*a+1]*R->kp; }
  mj_resetData(m, d); d->eq_active[E->es] = 0;
  double use[6] = {0, 1, G->S[0], G->S[1], G->S[2], G->S[3]}, start[6], dp[6] = {0, G->dt, G->df, G->df, G->df, G->df}, ds[6] = {0, G->sqt, G->sqf, G->sqf, G->sqf, G->sqf};
  for (int i = 0; i < 6; i++) { dp[i] *= use[i] * C->press; ds[i] *= use[i] * C->squeeze; start[i] = use[i] > 0 ? fmax(0, G->q[i] - .3) : G->q[i]; }
  // 時間割
  double S[9]; { double b[9] = {1.0, .7, .35, .7, 0, 1.3, .5, .25, .4}, mvs = 1.0+.7+.7+1.3+.5+.4, k = (C->T - .6)/mvs; for (int i = 0; i < 9; i++) S[i] = (i==2||i==7||i==4) ? b[i] : b[i]*k; S[1] += C->settle; }
  static const int CLF[9] = {0,0,1,1,1,1,1,0,0};
  double H = E->heading0 + uni(&r, 0, 6.28), hp = H; V3 U0 = {cos(hp), sin(hp), 0}; V3 st = {E->plate[0][0]-.02 - .06*U0[0], E->plate[0][1]-.17 - .06*U0[1], E->table};
  double R0[9], QA[4], PA[3], Rtil[9]; V3 O0 = {st[0], st[1], E->table + E->rest + E->w2 + 2e-4}, tmp; double Zyaw = hp;
  Sense s; memcpy(s.Rt, G->Rt, 72); memset(s.dv, 0, 24); V3 tipnom; for (int i = 0; i < 3; i++) tipnom[i] = G->rear[i] + E->L*G->Rt[3*i]; memcpy(s.tcp, tipnom, 24); s.gap = 24;
  world_R(G->Rt, G->sg, hp, 0, R0); mv(R0, G->rear, tmp); for (int i = 0; i < 3; i++) PA[i] = O0[i]-tmp[i]; mju_mat2Quat(QA, R0);
  double PB[3], QB[4]; pose(&s, G, E->plate[0][0], E->plate[0][1], E->top+.06, H, PB, QB);
  // 置く
  double *q = d->qpos; for (int i = 0; i < 3; i++) q[i] = PA[i] + (i==2)*.06; memcpy(q+3, QA, 32);
  for (int i = 0; i < 6; i++) q[E->qm[i]] = start[i];
  for (int e = 0; e < m->neq; e++) if (m->eq_type[e] == mjEQ_JOINT) { int a = m->jnt_qposadr[m->eq_obj1id[e]], b = m->jnt_qposadr[m->eq_obj2id[e]]; q[a] = m->eq_data[mjNEQDATA*e+1]*q[b]; }
  { double y = hp + nrm(&r)*1.5*M_PI/180, Rz[9] = {cos(y), -G->sg*sin(y), 0, sin(y), G->sg*cos(y), 0, 0, 0, G->sg}; for (int i = 0; i < 3; i++) q[E->qt+i] = O0[i] + (i<2)*nrm(&r)*.001; mju_mat2Quat(q+E->qt+3, Rz); q[E->qh] = 0; }
  for (int b = 0; b < E->nbean; b++) q[E->qb[b]] = 9; for (int b = 0; b < E->nbean; b++) put_bean(E, q, b, &r); double ban[MAXB] = {0};
  double *mp = d->mocap_pos, *mq = d->mocap_quat; mp[3] = st[0]; mp[4] = st[1]; mp[5] = st[2]; mq[4] = cos(hp/2); mq[5] = mq[6] = 0; mq[7] = sin(hp/2);
  const double TA = .55, TB = 1.0, TC = 1.4, TD = 1.85, TE = 2.85, READY = 4.0;
  static __thread double BP[NB][3], BQ[NB][4], BC[NB][6], BO[NB][64]; int no = E->qt + 8 + 3; if (no > 64) no = 64;
  double dP[3], dQ[4], tg[6], aP[3], aQ[4], aC[6]; for (int i = 0; i < 3; i++) dP[i] = aP[i] = PA[i] + (i==2)*.06; memcpy(dQ, QA, 32); memcpy(aQ, QA, 32); memcpy(tg, start, 48); memcpy(aC, start, 48);
  for (int k = 0; k < NB; k++) { memcpy(BP[k], aP, 24); memcpy(BQ[k], aQ, 32); memcpy(BC[k], aC, 48); memcpy(BO[k], q, no*8); }
  int da = (int)(R->da/dt), df = (int)(R->df/dt), dv = (int)(R->dv/dt); double ka = dt/fmax(R->ta, dt), kf = dt/fmax(R->tf, dt), LEAD = C->lead > 0 ? (R->da+R->ta)*R->lead : 0;
  double JP[9], JF[9]; for (int i = 0; i < 9; i++) { JP[i] = uni(&r, 0, 6.28); JF[i] = uni(&r, 4, 11); }
  int mode = 0, held = 0, target = -1, checked = 0, bad = 0, soft = 0, dead = 0, ncy = 0, npick = 0, readj = 0; double t0 = 0, hold[6], go = 0, go14 = NAN, gm = 24, cl = 0, tw = 0, lastopen = 0, tcheck = 0, tend = 0, dvs = R->dv; memcpy(hold, start, 48); V3 base = {0}, bRt = {0}, cA = {0}, prevtcp = {0}, PF = {0}; double pfP[3], pfQ[4], puP[3], puQ[4];
  const double TOP_ = C->topen;
  double WT[NWP], WP[NWP][3], WQ[NWP][4]; double hcur = H, hpick = H; V3 bO = {0}, bG = {0}; int hb = 0, justp = 0; double pa = 0, pb = 0, pt = 0; const double GS = G->gs; double driftsum = 0, gaperr = 0; int ngap = 0;
  for (int i = 0; i < n; i++) {
    double t = i*dt, tau = t - t0, te = t + LEAD; memcpy(BO[i % NB], q, no*8); double *ob = BO[((i - (dv < i ? dv : i)) % NB + NB) % NB];
    if (i % 15 == 0) gm = 2*E->L*sin(clip(2*E->ang - ob[E->qh], -.1, .4)/2)*1000 + nrm(&r)*R->gn;
    if (rec && i % 17 == 0 && i/17 < nrec) memcpy(rec + (size_t)(i/17)*nq, q, nq*8);
    int close = 0, fre = 0, again = 0; double curP[3], curQ[4];
    if (mode == 1) {                                                    // 置き台へ戻す
      double x = te - t0; V3 up = {puP[0], puP[1], puP[2]+.06};
      if (x < 1.3) { double z = sm(x/1.3); for (int k = 0; k < 3; k++) dP[k] = pfP[k]*(1-z) + up[k]*z + (k==2)*.03*sin(M_PI*z); slerp(pfQ, puQ, z, dQ); }
      else if (x < 1.95) { memcpy(dP, puP, 24); dP[2] += .06*(1 - sm((x-1.3)/.55)); memcpy(dQ, puQ, 32); }
      else if (!readj) memcpy(dP, puP, 24);
      else { double z = sm((tau-(2.2+TOP_+dvs))/.4); for (int k = 0; k < 3; k++) dP[k] = puP[k]*(1-z) + PA[k]*z; slerp(puQ, QA, z, dQ); }        // 離したら、上げずに、その場で正しい位置へずらす
      if (tau > 2.05) { double z = clip((tau-2.05)/TOP_, 0, 1); z = z < .7 ? z*.6/.7 : .6 + (z-.7)/.3*.4; for (int k = 0; k < 6; k++) tg[k] = (hold[k]+dp[k]+ds[k]*go)*(1-z) + start[k]*z; fre = 1; }
      if (tau > 2.05+TOP_+.15+dvs && !readj) {                                        // 置いたピンセットを見て、つかみに行く位置を合わせ直す
        readj = 1; double Rr[9], Qo[4]; memcpy(Qo, ob+E->qt+3, 32); mju_normalize4(Qo); mju_quat2Mat(Rr, Qo); double y = atan2(Rr[3], Rr[0]); if (fabs(remainder(y - hp, 6.28318530718)) > .5 || ob[E->qt+2] < E->table + E->rest - .002) { dead = 2; break; }
        Zyaw = y + nrm(&r)*1.0*M_PI/180; world_R(G->Rt, G->sg, Zyaw, 0, R0); mv(R0, G->rear, tmp); for (int k = 0; k < 3; k++) PA[k] = (k < 2 ? ob[E->qt+k] + nrm(&r)*.001 : O0[2]) - tmp[k]; mju_mat2Quat(QA, R0); }
      if (tau > 2.75 + TOP_ + dvs + LEAD) { mode = 0; t0 = t - TA; held = 0; go = 0; go14 = NAN; cl = 0; tw = 0; readj = 0; memcpy(s.Rt, G->Rt, 72); memcpy(s.tcp, tipnom, 24); }
    } else if (mode == 3) {                                             // 握ったまま置き台に押し当て、手の中で滑らせて元の位置へ戻す
      double x = te - t0; V3 up = {puP[0], puP[1], puP[2]+.05};
      if (x < 1.2) { double z = sm(x/1.2); for (int k = 0; k < 3; k++) dP[k] = pfP[k]*(1-z) + up[k]*z + (k==2)*.03*sin(M_PI*z); slerp(pfQ, puQ, z, dQ); }
      else if (x < 2.0) { memcpy(dP, puP, 24); dP[2] += .05*(1 - sm((x-1.2)/.8)); memcpy(dQ, puQ, 32); }
      else if (x < 2.25) memcpy(dP, puP, 24);
      else if (x < 2.65) { memcpy(dP, puP, 24); dP[2] += .05*sm((x-2.25)/.4); }
      else { double z = sm((x-2.65)/1.0); for (int k = 0; k < 3; k++) dP[k] = up[k]*(1-z) + PB[k]*z + (k==2)*.04*sin(M_PI*z); slerp(puQ, QB, z, dQ); }
      if (tau > 3.65 + R->da + R->ta) { mode = 2; again = 1; memcpy(curP, PB, 24); memcpy(curQ, QB, 32); hcur = H; }
    } else if (mode == 0) {                                             // つかむ
      double x = te - t0;
      if (x < TD) { memcpy(dP, PA, 24); dP[2] += .06*(1 - sm(x/TA*1.02)) + .10*sm((x-TC)/(TD-TC)); memcpy(dQ, QA, 32); }
      else { double z = sm((x-TD)/(TE-TD)); for (int k = 0; k < 3; k++) dP[k] = (PA[k]+(k==2)*.10)*(1-z) + PB[k]*z + (k==2)*.05*sin(M_PI*z); slerp(QA, QB, z, dQ); }
      if (tau < TA) { memcpy(tg, start, 48); fre = 1; }
      else if (tau < TB) {                                              // 開きが縮み始めた＝両側の指が触った、まで待つ
        cl = fmin(cl + (cl < .35 ? 1.7 : C->creep)*dt, 1.0); for (int k = 0; k < 6; k++) tg[k] = start[k] + cl*use[k]; soft = 1; fre = 1;
        if (gm < 22 && cl > .1) t0 = t - TB; else if (cl >= 1.0 && tw > 1.5) t0 = t - TB; else if (tau > TB - .03) { t0 += dt; tw += dt; }
      } else if (!held) { soft = 0; held = 1; for (int k = 0; k < 6; k++) hold[k] = use[k] > 0 ? q[E->qm[k]] - .0105*fmax(0, 24-gm) : start[k]; }
      close = tau > TE-.4 && tau < TE-.02;
      if (fabs(tau - (TE-.04)) < dt/2) { V3 A, B, O; tips(E, ob, A, B, O); for (int k = 0; k < 3; k++) cA[k] = (A[k]+B[k])/2; }
      if (tau > READY) { V3 A, B, O, e; tips(E, ob, A, B, O); for (int k = 0; k < 3; k++) { double md = (A[k]+B[k])/2; s.dv[k] = cA[k]-md; e[k] = md-tipnom[k]; }
        if (!(sqrt(dot(e, e)) < .06) || ob[E->qt+2] < E->top) { dead = 1; break; }
        out[5] = 1; go14 = go; sense(E, ob, &s); memcpy(base, s.tcp, 24); if (!npick) memcpy(bO, O, 24); for (int k = 0; k < 3; k++) bRt[k] = s.Rt[3*k+1]; memcpy(prevtcp, s.tcp, 24); mode = 2; bad = 0; npick++; again = 1; memcpy(curP, dP, 24); memcpy(curQ, dQ, 32); }
    } else {
      if (i % 5 == 0) { V3 A, B, O, e; tips(E, q, A, B, O); for (int k = 0; k < 3; k++) e[k] = (A[k]+B[k])/2 - s.tcp[k]; if (!(sqrt(dot(e, e)) < .045)) { dead = 1; break; }
        if (!checked && t >= tcheck + dvs) { checked = 1; if (gm < 4.5) { out[2]++; bad++; hcur = hpick; again = 1; memcpy(curP, dP, 24); memcpy(curQ, dQ, 32); } }
        else if (t >= tend) { double *x = q+E->qb[target]; int ok = hypot(x[0]-E->plate[1][0], x[1]-E->plate[1][1]) < E->plate_r && x[2] > E->top; if (ok) { out[1]++; bad = 0; } else { out[3]++; bad++; } again = 1; memcpy(curP, WP[NWP-1], 24); memcpy(curQ, WQ[NWP-1], 32); } }
      if (!again) { int k = 0; while (k < NWP-2 && te >= WT[k+1]) k++; double z = sm((te-WT[k])/fmax(WT[k+1]-WT[k], 1e-6)); for (int j = 0; j < 3; j++) dP[j] = WP[k][j]+(WP[k+1][j]-WP[k][j])*z; slerp(WQ[k], WQ[k+1], z, dQ); k = 0; while (k < NWP-2 && t >= WT[k+1]) k++; close = CLF[k]; }
    }
    if (again) {                                                        // 次の1粒
      if (target >= 0) { double *x = q+E->qb[target]; if (hypot(x[0]-E->plate[0][0], x[1]-E->plate[0][1]) > E->plate_r-.004 || x[2] < E->top || x[2] > E->top+.02) { put_bean(E, q, target, &r); mju_zero(d->qvel + E->vb + 6*target, 6); ban[target] = 0; } else ban[target]++; }
      ncy++; sense(E, ob, &s); for (int k = 0; k < 3; k++) s.tcp[k] += nrm(&r)*R->tn/1000; V3 e; for (int k = 0; k < 3; k++) e[k] = s.tcp[k]-prevtcp[k]; driftsum += sqrt(dot(e, e))*1000; memcpy(prevtcp, s.tcp, 24); gaperr += fabs(s.gap - C->gap_open); ngap++;
      for (int k = 0; k < 3; k++) e[k] = s.tcp[k]-base[k]; double drift = sqrt(dot(e, e))*1000, c = 0; for (int k = 0; k < 3; k++) c += s.Rt[3*k+1]*bRt[k]; double turn = acos(clip(c, -1, 1))*180/M_PI; out[6] = drift;
      double dn = 0; { V3 A, B, O; tips(E, ob, A, B, O); double fr = GS/E->L; V3 gp; for (int k = 0; k < 3; k++) gp[k] = O[k]*(1-fr) + (A[k]+B[k])/2*fr; if (!hb) { hb = 1; memcpy(bG, gp, 24); } for (int k = 0; k < 3; k++) dn -= G->sg*(gp[k]-bG[k])*G->Rt[3*k+2]*1000;     // 握っている所の、寝かせたとき下向きのずれ
        double tl = 0; for (int k = 0; k < 3; k++) tl += s.Rt[3*k]*G->Rt[3*k+2]; if (justp) { out[4] += 1; if (out[4] < 1.5) { pa = dn; pt = tl*57.3; } justp = 0; } dn += nrm(&r)*.4; O[0] = gp[0]; O[1] = gp[1]; O[2] = gp[2];
        if (C->recenter > 0 && dn > C->recenter && !(C->retry > 1 && out[4] > .5) && t < secs - 9) { world_R(G->Rt, G->sg, hp, 0, R0); mv(R0, O, tmp); V3 tz; mv(R0, bG, tz); if (out[4] < .5) { pb = dn; } memcpy(pfP, curP, 24); memcpy(pfQ, curQ, 32); for (int k = 0; k < 3; k++) puP[k] = O0[k] + (k == 0 ? GS*cos(hp) : k == 1 ? GS*sin(hp) : 0) - (k < 2 ? tmp[k] : tz[2]) - (k==2)*C->over/1000; mju_mat2Quat(puQ, R0); mode = 3; t0 = t; justp = 1; target = -1; continue; } }
      if (C->regrasp > 0 && (drift > C->drift || turn > C->turn || bad >= 3) && t < secs - 14) { V3 A, B, O; tips(E, ob, A, B, O); double Rp[9]; world_R(s.Rt, G->sg, hp, 0, Rp); mv(Rp, O, tmp); memcpy(pfP, curP, 24); memcpy(pfQ, curQ, 32); for (int k = 0; k < 3; k++) puP[k] = O0[k] + (k==2)*.0006 - tmp[k]; mju_mat2Quat(puQ, Rp); mode = 1; t0 = t; out[4]++; target = -1; readj = 0; }
      else { // 向きの合う豆を選ぶ
        double bh = H; int bi = choose(m, E, q, H, C->span, ban, C->wang, C->wrot, hcur, &r, &bh);
        target = bi; hpick = bh; double *x = q+E->qb[bi], px = x[0]+nrm(&r)*.00112, py = x[1]+nrm(&r)*.00112, zt = .0021+nrm(&r)*.0003, a = uni(&r, 0, 6.28), rr = .035*sqrt(u01(&r)), Dx = E->plate[1][0]+rr*cos(a), Dy = E->plate[1][1]+rr*sin(a), hd = H + clip(remainder(bh-H, 2*M_PI)*180/M_PI, -15, 60)*M_PI/180, U = .045;
        double X[NWP][4] = {{0,0,0,0},{px,py,U,bh},{px,py,zt,bh},{px,py,zt,bh},{px,py,U,bh},{px,py,U,bh},{Dx,Dy,U,hd},{Dx,Dy,.010,hd},{Dx,Dy,.010,hd},{Dx,Dy,U,hd}}; double tt = t;
        for (int k = 0; k < NWP; k++) { WT[k] = tt; if (k == 0) { memcpy(WP[0], curP, 24); memcpy(WQ[0], curQ, 32); } else pose(&s, G, X[k][0], X[k][1], E->top+X[k][2], X[k][3], WP[k], WQ[k]); if (k < 9) { double dh = k == 0 ? fabs(remainder(bh-hcur, 2*M_PI)) : k == 5 ? fabs(remainder(hd-bh, 2*M_PI)) : 0; tt += fmax(S[k], 1.875*dh/C->omax); } } hcur = hd;
        tcheck = WT[4]; checked = 0; tend = WT[NWP-1]; memcpy(dP, curP, 24); memcpy(dQ, curQ, 32); close = 0; } }
    if (!fre && held) {
      if (close) { go = fmin(go + dt/.22, 1.0); lastopen = t; }
      else if (C->ff > 0 && isfinite(go14)) { go += clip(go14-go, -3*dt, 3*dt); if (t-lastopen > .45+dvs && i % 15 == 0) go14 = clip(go14 + C->adapt*(gm-C->gap_open), -1.2, .9); }
      else go = clip(go + dt*clip((C->ff > 0 ? .15 : .6)*(gm-C->gap_open), -3, 3), -1.2, 1.0);
      for (int k = 0; k < 6; k++) tg[k] = hold[k] + dp[k] + ds[k]*go; }
    // 遅れと揺れ
    int c = i % NB; memcpy(BP[c], dP, 24); memcpy(BQ[c], dQ, 32); memcpy(BC[c], tg, 48); int ia = ((i-(da < i ? da : i)) % NB + NB) % NB, ic = ((i-(df < i ? df : i)) % NB + NB) % NB; double sgn = 0, nn = 0; for (int k = 0; k < 4; k++) sgn += BQ[ia][k]*aQ[k]; sgn = sgn < 0 ? -1 : 1;
    for (int k = 0; k < 3; k++) { aP[k] += (BP[ia][k]-aP[k])*ka; double j = 0; for (int a = 0; a < 3; a++) j += sin(JF[3*a+k]*6.283*t + JP[3*a+k]); mp[k] = aP[k] + j/1.22*R->jit/1000; } for (int k = 0; k < 4; k++) { aQ[k] += (BQ[ia][k]*sgn-aQ[k])*ka; nn += aQ[k]*aQ[k]; } nn = sqrt(nn); for (int k = 0; k < 4; k++) mq[k] = aQ[k] /= nn;
    static const double LIM[6] = {.1, .016, .016, .016, .016, .016}; for (int k = 0; k < 6; k++) { aC[k] += (BC[ic][k]-aC[k])*kf; d->ctrl[k] = soft ? fmin(aC[k], q[E->qm[k]]+LIM[k]) : aC[k]; }
    if (R->push > 0) { if (i % 100 == 0) { for (int k = 0; k < 3; k++) PF[k] = nrm(&r); norm_(PF); double a = (u01(&r) < .35 && held && (mode > 0 || tau > 2.0)) ? R->push : 0; for (int k = 0; k < 3; k++) PF[k] *= a; }
      double Rr[9], Qo[4]; memcpy(Qo, q+E->qt+3, 32); mju_normalize4(Qo); mju_quat2Mat(Rr, Qo); V3 a, tq; for (int k = 0; k < 3; k++) a[k] = q[E->qt+k] + Rr[3*k]*E->L - d->xipos[3*E->ba+k]; cross(a, PF, tq); double *xf = d->xfrc_applied + 6*E->ba; for (int k = 0; k < 3; k++) { xf[k] = PF[k]; xf[3+k] = tq[k]; } }
    mj_step(m, d); out[0] = t; }
  if (C->retry > 0 && out[4] > 0) { out[2] = pb; out[3] = pa; out[6] = pt; }
  if (!dead) out[0] = secs; out[8] = dead*10 + mode; if (0) out[8] = 0; out[7] = ncy > 1 ? driftsum/(ncy-1) : 99; out[9] = ncy; }

// n回ぶんを並列で。out は 10個ずつ
void batch(const mjModel *m0, const Env *E, int n, const Grip *G, const Ctl *C, const Real *R, const uint64_t *seed, double secs, double *out, double *rec, int nrec) {
#pragma omp parallel
  { mjModel *m = mj_copyModel(NULL, m0); mjData *d = mj_makeData(m);
#pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) run(m0, m, d, E, G+i, C+i, R+i, seed[i], secs, out+10*i, rec ? rec + (size_t)i*nrec*m->nq : NULL, nrec);
    mj_deleteData(d); mj_deleteModel(m); } }
int sizes(int *a) { a[0] = sizeof(Env); a[1] = sizeof(Grip)/8; a[2] = sizeof(Ctl)/8; a[3] = sizeof(Real)/8; return 0; }
