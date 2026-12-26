#pragma once
#include <mujoco/mujoco.h>
#include <iomanip>
#include <sstream>
#include <string>

// Generate a self-contained MJCF from the same link table. Use only the
// geometry, physical constants and actuated hinge definitions. MuJoCo builds
// its own inertia tensors, kinematics, equations of motion, limits and contacts.
static std::string xyz(X3Vec a) {
    std::ostringstream out;
    out << std::setprecision(9) << a.x << ' ' << a.y << ' ' << a.z;
    return out.str();
}

static void write_body(std::ostream& out, const X3Model& m, int i) {
    const auto& link = m.link[i];
    out << "<body name=\"body" << i << "\" pos=\"" << xyz(link.anchor) << "\">\n";
    if (!i) out << "<freejoint/>\n";
    for (int j = link.first; j < link.end; ++j) {
        const auto& h = m.joint[j];
        out << "<joint type=\"hinge\" name=\"axis" << j << "\" axis=\"" << xyz(h.axis)
            << "\" range=\"" << h.lo << ' ' << h.hi << "\" armature=\"" << h.rotor
            << "\" solreflimit=\"0.004 2\" solimplimit=\"0.99 0.99 0.001\"/>\n";
    }
    for (int j = 0; j < m.nc; ++j) {
        const auto& c = m.cap[j];
        if (c.body != i) continue;
        X3Vec r = c.halfLength*c.axis;
        out << "<geom type=\"capsule\" name=\"cap" << j << "\" contype=\"1\" conaffinity=\"0\""
            << " fromto=\"" << xyz(c.center-r) << ' ' << xyz(c.center+r) << "\" size=\""
            << c.radius << "\" mass=\"" << c.mass << "\"/>\n";
    }
    for (int j = i+1; j < m.nb; ++j)
        if (m.link[j].parent == i) write_body(out,m,j);
    out << "</body>\n";
}

static std::string mjcf(const X3Model& m) {
    std::ostringstream out;
    out << std::setprecision(9)
        << "<mujoco model=\"MetalHuman\">\n<compiler angle=\"radian\"/>\n"
        << "<option integrator=\"Euler\" timestep=\"0.002\" gravity=\"0 0 -9.81\" cone=\"elliptic\"/>\n"
        << "<default><geom condim=\"3\" friction=\"" << m.mu << " 0 0\" solref=\""
        << m.timeConstant << ' ' << m.dampingRatio << "\" solimp=\"" << m.impedance
        << ' ' << m.impedance << " 0.001\"/></default>\n<worldbody>\n"
        << "<geom name=\"floor\" type=\"plane\" size=\"0 0 0.1\" contype=\"0\" conaffinity=\"1\"/>\n";
    write_body(out,m,0);
    out << "</worldbody>\n</mujoco>\n";
    return out.str();
}

static mjModel* reference_model(const X3Model& m) {
    char error[2048] = {};
    auto spec = mj_parseXMLString(mjcf(m).c_str(),nullptr,error,sizeof(error));
    auto model = spec ? mj_compile(spec,nullptr) : nullptr;
    if (!model) {
        std::fprintf(stderr,"MuJoCo: %s\n",spec ? mjs_getError(spec) : error);
        std::exit(2);
    }
    mj_deleteSpec(spec);
    if (model->nv != m.n || model->nq != m.n+1 || model->ngeom != m.nc+1 ||
        model->nbody != m.nb+1 || model->nu || std::abs(mj_getTotalmass(model)-70.) > 1e-4)
        std::exit(2);
    for (int j = 6; j < m.n; ++j) {
        int id = mj_name2id(model,mjOBJ_JOINT,("axis"+std::to_string(j)).c_str());
        if (id < 0 || model->jnt_dofadr[id] != j || model->jnt_qposadr[id] != j+1) std::exit(2);
    }
    for (int j = 0; j < m.nc; ++j)
        if (mj_name2id(model,mjOBJ_GEOM,("cap"+std::to_string(j)).c_str()) != j+1) std::exit(2);
    return model;
}

// Free joint angular velocities are local in MuJoCo and world-frame in X3.
static void reference_start(mjData* d, const X3State& s) {
    auto& r = s.rot;
    const mjtNum mat[] = {r.x.x,r.y.x,r.z.x, r.x.y,r.y.y,r.z.y, r.x.z,r.y.z,r.z.z};
    mju_mat2Quat(d->qpos+3,mat);
    mju_normalize4(d->qpos+3);
    for (int j = 0; j < 3; ++j) {
        d->qpos[j] = s.pos[j];
        d->qvel[j] = s.v[j];
    }
    X3Vec w = x3v(s.v[3],s.v[4],s.v[5]);
    d->qvel[3] = x3dot(w,r.x);
    d->qvel[4] = x3dot(w,r.y);
    d->qvel[5] = x3dot(w,r.z);
    for (int j = 6; j < X3_DOF; ++j) {
        d->qpos[j+1] = s.q[j];
        d->qvel[j] = s.v[j];
    }
}

static void reference_read(X3State& s, const mjData* d) {
    mjtNum r[9];
    mju_quat2Mat(r,d->qpos+3);
    s.rot = X3Rot{x3v(r[0],r[3],r[6]),x3v(r[1],r[4],r[7]),x3v(r[2],r[5],r[8])};
    s.pos = x3v(d->qpos[0],d->qpos[1],d->qpos[2]);
    X3Vec w = x3mul(s.rot,x3v(d->qvel[3],d->qvel[4],d->qvel[5]));
    for (int j = 0; j < 3; ++j) {
        s.v[j] = d->qvel[j];
        s.v[3+j] = w[j];
    }
    for (int j = 6; j < X3_DOF; ++j) {
        s.q[j] = d->qpos[j+1];
        s.v[j] = d->qvel[j];
    }
}

static void reference_step(const X3Model& m, MhState& s, const MhAction& a,
                           const mjModel* model, mjData* d) {
    MhTargets target;
    mh_targets(s,a,target);
    s.load[0] = s.load[1] = 0.f;
    for (int sub = 0; sub < MH_SUB; ++sub) {
        X3Drive drive;
        mh_drive(m,s.body,target,drive);
        // These are relative joint torques. The six root entries stay zero.
        for (int j = 6; j < m.n; ++j) d->qfrc_applied[j] = drive.torque[j];
        mj_step(model,d);
        reference_read(s.body,d);
        s.failure = mh_health(s.body);
        for (auto& warning : d->warning) if (warning.number) s.failure = MH_INVALID;
        for (int j = 0; !s.failure && j < d->ncon; ++j) {
            auto& contact = d->contact[j];
            if (contact.geom[0] != 0 || contact.geom[1] < 1) std::exit(2);
            mjtNum force[6] = {};
            mj_contactForce(model,d,j,force);
            s.failure = mh_contact(s,contact.geom[1]-1,float(force[0]*model->opt.timestep));
        }
        if (s.failure) break;
    }
    ++s.tick;
}
