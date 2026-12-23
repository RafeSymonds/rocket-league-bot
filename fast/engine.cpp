// Batched 1v1 Rocket League environment for BotBoi, on top of RocketSim.
//
// Reproduces botboi/obs.py, rewards.py, mutators.py and env.py for 1v1, so a
// policy trained here loads in BotBoi's evaluator, exporter and RLBot runtime.
// fast/test_parity.py compares both implementations step by step.
//
// Arenas are split into groups. While the GPU picks actions for one group, a
// background thread simulates another one (begin_step / wait_step).
#include "RocketSim.h"
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <omp.h>
using namespace RocketSim;

static constexpr int OBS = 163, TICK_SKIP = 8, PADS = 34, SLOT = 28;
static constexpr float PI_F = 3.14159265358979f, GOAL_Y = 5215.5f, BACK_NET_Y = 6000.f;
enum { W_GOAL, W_TOUCH, W_STRONG, W_TOWARD_GOAL, W_SPEED_BALL, W_FACE, W_AIR, W_PICKUP, W_SAVE, W_DEMO, N_W };
enum { S_STEPS, S_GOALS, S_TOUCHES, S_AERIAL, S_DEMOS, S_BALL_SPEED, S_CAR_SPEED, S_AIR, S_BOOST, S_EPISODES, S_OWN_GOALS, N_S };
static const float PAD_POS[PADS][2] = {{0,-4240},{-1792,-4184},{1792,-4184},{-3072,-4096},{3072,-4096},{-940,-3308},{940,-3308},{0,-2816},{-3584,-2484},{3584,-2484},{-1788,-2300},{1788,-2300},{-2048,-1036},{0,-1024},{2048,-1036},{-3584,0},{-1024,0},{1024,0},{3584,0},{-2048,1036},{0,1024},{2048,1036},{-1788,2300},{1788,2300},{-3584,2484},{3584,2484},{0,2816},{-940,3310},{940,3308},{-3072,4096},{3072,4096},{-1792,4184},{1792,4184},{0,4240}};

struct Snap { CarState c[2]; BallState b; float pad[PADS]; int touches[2]; };

struct Env {
    Arena* arena; Car* car[2]; int padIdx[PADS]; std::mt19937 rng;
    Snap s; float prevBoost[2]; Vec prevBallVel; bool prevDemo[2]; int steps, lastTouch, lastTouchCar;
    double stats[N_S] = {};
    float U(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }

    void init(unsigned seed) {
        rng.seed(seed); arena = Arena::Create(GameMode::SOCCAR);
        car[0] = arena->AddCar(Team::BLUE); car[1] = arena->AddCar(Team::ORANGE);
        auto& p = arena->GetBoostPads();
        for (int i = 0; i < PADS; i++) {
            float best = 1e9; for (int j = 0; j < (int)p.size(); j++) {
                float dx = p[j]->config.pos.x - PAD_POS[i][0], dy = p[j]->config.pos.y - PAD_POS[i][1], d = dx*dx + dy*dy;
                if (d < best) { best = d; padIdx[i] = j; } }
        }
    }
    void place(int k, float x, float y, float yaw, float speed, float boost) {
        CarState c; c.pos = Vec(x, y, 17.f); c.vel = Vec(cosf(yaw)*speed, sinf(yaw)*speed, 0); c.angVel = Vec(0,0,0);
        c.rotMat = Angle(yaw, 0, 0).ToRotMat(); c.boost = boost; c.isOnGround = true;
        for (auto& w : c.wheelsWithContact) w = true;
        car[k]->SetState(c); car[k]->controls = CarControls();
        // SetState leaves the wheels as the previous episode had them.
        for (int i = 0; i < 4; i++) { auto& wh = car[k]->_bulletVehicle.m_wheelInfo[i]; wh.m_steerAngle = wh.m_engineForce = wh.m_brake = 0; wh.m_latFriction = wh.m_longFriction = 0; wh.m_impulse.setZero(); }
    }
    void begin(const BallState& b) {
        arena->ball->SetState(b);
        for (auto* p : arena->GetBoostPads()) p->SetState(BoostPadState());
        capture(arena->tickCount + 1); s.touches[0] = s.touches[1] = 0;
        for (int k = 0; k < 2; k++) { prevBoost[k] = sqrtf(s.c[k].boost * .01f); prevDemo[k] = false; }
        prevBallVel = s.b.vel; steps = lastTouch = 0; lastTouchCar = -1;
    }
    void reset(float kickoffProb) {
        BallState b;
        if (U(0,1) < kickoffProb) {
            static const float X[5] = {-2048,2048,-256,256,0}, Y[5] = {-2560,-2560,-3840,-3840,-4608}, A[5] = {.25f,.75f,.5f,.5f,.5f};
            int i = rng() % 5; b.pos = Vec(0, 0, 93.15f);
            place(0, X[i], Y[i], A[i]*PI_F, 0, 33.3f); place(1, -X[i], -Y[i], (A[i]-1)*PI_F, 0, 33.3f);
        } else {
            float bx = U(-3500,3500), by = U(-4500,4500);
            if (U(0,1) < .3f) { b.pos = Vec(bx, by, U(300,1400)); b.vel = Vec(U(-1000,1000), U(-1000,1000), U(-300,600)); }
            else { b.pos = Vec(bx, by, 91.25f); b.vel = Vec(U(-1200,1200), U(-1200,1200), 0); }
            float px[2], py[2];
            for (int k = 0; k < 2; k++) {
                do { px[k] = U(-3500,3500); py[k] = U(-4500,4500); }
                while (hypotf(px[k]-bx, py[k]-by) < 400 || (k && hypotf(px[1]-px[0], py[1]-py[0]) < 300));
                float yaw = U(-PI_F, PI_F), sp = U(0,1) < .8f ? U(0,1800) : 0; place(k, px[k], py[k], yaw, sp, U(0,100));
            }
        }
        begin(b);
    }
    void capture(uint64_t since) {
        for (int k = 0; k < 2; k++) {
            s.c[k] = car[k]->GetState();
            auto& h = s.c[k].ballHitInfo; s.touches[k] = h.isValid && h.tickCountWhenHit >= since;
        }
        s.b = arena->ball->GetState();
        auto& p = arena->GetBoostPads(); for (int i = 0; i < PADS; i++) s.pad[i] = p[padIdx[i]]->_internalState.cooldown;
    }
    static bool ground(const CarState& c) { return c.wheelsWithContact[0]+c.wheelsWithContact[1]+c.wheelsWithContact[2]+c.wheelsWithContact[3] >= 3; }
    static bool hasFlip(const CarState& c) { return !c.hasDoubleJumped && !c.hasFlipped && c.airTimeSinceJump < 1.25f; }
    static float* put(float* o, const Vec& v, float g, float s) { o[0]=v.x*g*s; o[1]=v.y*g*s; o[2]=v.z*s; return o+3; }
    static float* pos(float* o, const Vec& v, float g) { o[0]=v.x*g/4096; o[1]=v.y*g/5120; o[2]=v.z/2044; return o+3; }
    static float* local(float* o, const Vec& d, const RotMat& r, float s) { o[0]=d.Dot(r.forward)*s; o[1]=d.Dot(r.right)*s; o[2]=d.Dot(r.up)*s; return o+3; }
    static float* block(float* o, const CarState& c, float g) {
        o = pos(o, c.pos, g); o = put(o, c.rotMat.forward, g, 1); o = put(o, c.rotMat.up, g, 1);
        o = put(o, c.vel, g, 1/2300.f); o = put(o, c.angVel, g, 1/PI_F);
        *o++ = c.boost/100; *o++ = ground(c); *o++ = hasFlip(c); *o++ = c.demoRespawnTimer/3;
        *o++ = c.boostingTime > 0 && c.boost > 0; *o++ = c.supersonicTime > 0; return o;
    }
    void obs(int k, float* o) const {
        const CarState &c = s.c[k], &e = s.c[1-k]; float g = k ? -1.f : 1.f; float* start = o;
        o = pos(o, s.b.pos, g); o = put(o, s.b.vel, g, 1/2300.f); o = put(o, s.b.angVel, g, 1/PI_F);
        for (int i = 0; i < PADS; i++) *o++ = s.pad[k ? PADS-1-i : i] * .1f;
        o = block(o, c, g);
        bool hf = hasFlip(c);
        *o++ = c.lastControls.jump; *o++ = c.handbrakeVal; *o++ = c.hasJumped; *o++ = c.isJumping; *o++ = c.hasFlipped;
        *o++ = c.isFlipping; *o++ = c.hasDoubleJumped; *o++ = !ground(c) && !c.lastControls.jump && hf;
        *o++ = c.hasJumped && hf ? 1 - std::min(c.airTimeSinceJump, 1.25f)/1.25f : 0;
        o = local(o, s.b.pos - c.pos, c.rotMat, 1/4096.f); o = local(o, s.b.vel - c.vel, c.rotMat, 1/2300.f);
        std::memset(o, 0, 3*SLOT*sizeof(float)); o += SLOT;          // no teammate in 1v1
        *o++ = 1; o = block(o, e, g); o = local(o, e.pos - c.pos, c.rotMat, 1/4096.f); o = local(o, e.vel - c.vel, c.rotMat, 1/2300.f);
        (void)start;
    }
    // Returns 0 = running, 1 = goal, 2 = timeout.
    int step(const int* act, const float* table, const float* w, float* rew, int noTouchSteps, int maxSteps) {
        uint64_t t0 = arena->tickCount; arena->Step(1);              // RLBot applies controls one tick late
        for (int k = 0; k < 2; k++) {
            const float* a = table + act[k]*8; auto& c = car[k]->controls;
            c.throttle=a[0]; c.steer=a[1]; c.pitch=a[2]; c.yaw=a[3]; c.roll=a[4]; c.jump=a[5]>0; c.boost=a[6]>0; c.handbrake=a[7]>0;
        }
        arena->Step(TICK_SKIP-1); capture(t0); steps++;
        bool goal = fabsf(s.b.pos.y) > GOAL_Y; int scorer = s.b.pos.y > 0 ? 0 : 1; float comp[2];
        for (int k = 0; k < 2; k++) {
            const CarState &c = s.c[k], &e = s.c[1-k]; Vec tg = Vec(0, k ? -BACK_NET_Y : BACK_NET_Y, 0) - s.b.pos;
            comp[k] = w[W_TOWARD_GOAL] * s.b.vel.Dot(tg) / std::max(tg.Length(), 1e-6f) / 6000;
            if (s.touches[k]) comp[k] += w[W_STRONG] * (s.b.vel - prevBallVel).Length() / 6000;
            bool demo = e.demoRespawnTimer > 0 && !prevDemo[1-k] && c.carContact.cooldownTimer > 0 && c.carContact.otherCarID == car[1-k]->id;
            if (demo) comp[k] += w[W_DEMO];
            Vec tb = s.b.pos - c.pos; float d = std::max(tb.Length(), 1e-6f), bn = sqrtf(c.boost*.01f);
            rew[k] = (goal ? (scorer == k ? w[W_GOAL] : -w[W_GOAL]) : 0) + w[W_TOUCH]*(s.touches[k] > 0)
                   + w[W_SPEED_BALL]*std::max(0.f, c.vel.Dot(tb)/d/2300) + w[W_FACE]*c.rotMat.forward.Dot(tb)/d
                   + w[W_AIR]*!ground(c) + w[W_PICKUP]*std::max(0.f, bn - prevBoost[k]) + w[W_SAVE]*bn;
            prevBoost[k] = bn;
            stats[S_TOUCHES] += s.touches[k]; stats[S_AERIAL] += s.touches[k] && s.b.pos.z > 300; stats[S_CAR_SPEED] += c.vel.Length()/2;
            stats[S_AIR] += !ground(c)*.5; stats[S_BOOST] += c.boost/2; stats[S_DEMOS] += c.demoRespawnTimer > 0 && !prevDemo[k];
        }
        for (int k = 0; k < 2; k++) { rew[k] += .5f*(comp[k]-comp[1-k]); prevDemo[k] = s.c[k].demoRespawnTimer > 0; if (s.touches[k]) { lastTouch = steps; lastTouchCar = k; } }
        prevBallVel = s.b.vel; stats[S_STEPS]++; stats[S_BALL_SPEED] += s.b.vel.Length();
        bool out = !goal && (steps - lastTouch >= noTouchSteps || steps >= maxSteps);
        if (goal) { stats[S_GOALS]++; stats[S_OWN_GOALS] += lastTouchCar == 1 - scorer; }
        if (goal || out) stats[S_EPISODES]++;
        return goal ? 1 : out ? 2 : 0;
    }
};

struct Engine {
    int groups, per, threads; std::vector<Env> env; std::vector<float> table; float w[N_W]; float kickoff; int noTouch, maxSteps;
    struct Job { int g; const int* act; float *obs, *rew, *fin; unsigned char* done; }; Job job{}; 
    std::mutex m; std::condition_variable cv; std::atomic<int> state{0}; bool quit = false; std::thread th;
    void run(const Job& j) {
        #pragma omp parallel for schedule(dynamic, 2) num_threads(threads)
        for (int i = 0; i < per; i++) {
            Env& e = env[j.g*per + i]; int d = e.step(j.act + 2*i, table.data(), w, j.rew + 2*i, noTouch, maxSteps);
            j.done[i] = d;
            if (d) { if (j.fin) for (int k = 0; k < 2; k++) e.obs(k, j.fin + (2*i+k)*OBS); e.reset(kickoff); }
            for (int k = 0; k < 2; k++) e.obs(k, j.obs + (2*i+k)*OBS);
        }
    }
    void loop() { for (;;) { std::unique_lock<std::mutex> l(m); cv.wait(l, [&]{ return state == 1 || quit; }); if (quit) return; Job j = job; l.unlock(); run(j); { std::lock_guard<std::mutex> g(m); state = 2; } cv.notify_all(); } }
};

extern "C" {
Engine* eng_new(const char* meshes, int groups, int per, int threads, unsigned seed, const float* table, int nAct, const float* w, float kickoff, float noTouchSec, float maxSec) {
    if (RocketSim::GetStage() != RocketSimStage::INITIALIZED) RocketSim::Init(meshes, true);
    auto* e = new Engine; e->groups=groups; e->per=per; e->threads=threads; e->env.resize(groups*per); e->table.assign(table, table+nAct*8);
    std::memcpy(e->w, w, sizeof e->w); e->kickoff=kickoff; e->noTouch=(int)(noTouchSec*15); e->maxSteps=(int)(maxSec*15);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (int i = 0; i < groups*per; i++) { e->env[i].init(seed + 7919u*i); e->env[i].reset(kickoff); }
    e->th = std::thread([e]{ e->loop(); }); return e;
}
void eng_obs(Engine* e, int g, float* o) { for (int i = 0; i < e->per; i++) for (int k = 0; k < 2; k++) e->env[g*e->per+i].obs(k, o + (2*i+k)*OBS); }
void eng_begin(Engine* e, int g, const int* act, float* obs, float* rew, float* fin, unsigned char* done) { { std::lock_guard<std::mutex> l(e->m); e->job = {g, act, obs, rew, fin, done}; e->state = 1; } e->cv.notify_all(); }
void eng_wait(Engine* e) { std::unique_lock<std::mutex> l(e->m); e->cv.wait(l, [&]{ return e->state != 1; }); }
void eng_weights(Engine* e, const float* w) { std::memcpy(e->w, w, sizeof e->w); }
void eng_stats(Engine* e, double* out) { for (int j = 0; j < N_S; j++) { out[j] = 0; for (auto& v : e->env) { out[j] += v.stats[j]; v.stats[j] = 0; } } }
// Test and recording helpers. car = x,y,yaw,speed,boost per car. ball = pos, vel.
void eng_set(Engine* e, int i, const float* ball, const float* c) { auto& v = e->env[i]; for (int k = 0; k < 2; k++) v.place(k, c[k*5], c[k*5+1], c[k*5+2], c[k*5+3], c[k*5+4]); BallState b; b.pos = Vec(ball[0],ball[1],ball[2]); b.vel = Vec(ball[3],ball[4],ball[5]); v.begin(b); }
void eng_pose(Engine* e, int i, float* o) { auto& s = e->env[i].s; o[0]=s.b.pos.x; o[1]=s.b.pos.y; o[2]=s.b.pos.z; for (int k = 0; k < 2; k++) { auto& c = s.c[k]; float* p = o+3+5*k; p[0]=c.pos.x; p[1]=c.pos.y; p[2]=c.pos.z; p[3]=atan2f(c.rotMat.forward.y, c.rotMat.forward.x); p[4]=c.boost; } }
void eng_free(Engine* e) { { std::lock_guard<std::mutex> l(e->m); e->quit = true; } e->cv.notify_all(); e->th.join(); for (auto& v : e->env) delete v.arena; delete e; }
}
