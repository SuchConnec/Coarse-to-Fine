// Read-only descriptors evaluated with the frozen GPTS geometry and penalty law.
#include "nurbs_gpts_bridge.cpp"

OCB_EXPORT int local_fields(void* handle, int count, const int* ids,
                            const double* x, const double* velocity,
                            double* fields, double* audit) {
    try {
        auto& m = *static_cast<ocb::Model*>(handle);
        if (!m.mapped) m.map_nodes(count, ids, x);
        m.update_controls(x);
        std::fill(fields, fields + count * 9, 0.0);
        std::fill(audit, audit + 3, 0.0);
        std::vector<ocb::Vec> cv(m.control_count);
        for (int c = 0; c < m.control_count; ++c)
            for (int j = 0; j < m.boundary_count; ++j) {
                int n = m.boundary_index[j];
                cv[c] += ocb::Vec{velocity[3*n], velocity[3*n+1]} *
                         m.inverse_projection[c*m.boundary_count+j];
            }
        double lo=m.knots[m.degree], hi=m.knots[m.control_count];
        std::vector<ocb::Vec> seeds(65);
        for (int i=0; i<65; ++i) seeds[i]=m.at(lo+(hi-lo)*i/64.0);
        for (int e=0; e<m.slave_count-1; ++e) {
            int ia=m.slave_index[e], ib=m.slave_index[e+1];
            ocb::Vec a{x[3*ia],x[3*ia+1]}, b{x[3*ib],x[3*ib+1]};
            ocb::Vec va{velocity[3*ia],velocity[3*ia+1]};
            ocb::Vec vb{velocity[3*ib],velocity[3*ib+1]};
            double jac=.5*ocb::norm(b-a);
            if (!(jac>0)) throw std::runtime_error("Degenerate descriptor edge");
            for (int q=0; q<m.order; ++q) {
                double wa=.5*(1-m.gauss[q]), wb=1-wa;
                auto point=a*wa+b*wb;
                int best=0;
                for (int i=1; i<65; ++i)
                    if (ocb::dot(seeds[i]-point,seeds[i]-point)<
                        ocb::dot(seeds[best]-point,seeds[best]-point)) best=i;
                double u=m.refine_projection(point,lo+(hi-lo)*best/64.0);
                if (m.is_open_endpoint(u)) continue;
                auto tangent=m.at(u,1);
                double speed=ocb::norm(tangent);
                if (!(speed>1e-12)) throw std::runtime_error("Degenerate descriptor tangent");
                ocb::Vec normal{tangent.y/speed,-tangent.x/speed};
                double gap=ocb::dot(point-m.at(u),normal), depth=std::max(-gap,0.0);
                if (depth>8*m.transition) throw std::runtime_error("Descriptor penetration out of verified range");
                auto basis=m.basis(u);
                ocb::Vec vm;
                std::vector<double> master_shape(m.boundary_count,0.0);
                for (int c=0; c<m.control_count; ++c) {
                    vm += cv[c]*basis[c];
                    for (int j=0; j<m.boundary_count; ++j)
                        master_shape[j] += basis[c]*m.inverse_projection[c*m.boundary_count+j];
                }
                auto relative=vm-(va*wa+vb*wb);
                double ds=m.gauss_weights[q]*jac;
                double proximity=std::exp(-std::pow(std::max(gap,0.0)/.01,2));
                double pressure=m.pressure(depth), norm_shape=0;
                for (double s:master_shape) norm_shape+=std::abs(s);
                auto deposit=[&](int node,double location_weight,double force_weight,double sign) {
                    double* f=fields+node*9;
                    double w=ds*location_weight*proximity;
                    f[0]+=w;
                    f[1]+=w*gap;
                    f[2]+=w*normal.x*sign; f[3]+=w*normal.y*sign;
                    f[4]+=w*relative.x*sign; f[5]+=w*relative.y*sign;
                    f[6]+=ds*location_weight*pressure;
                    f[7]+=ds*m.thickness*force_weight*pressure*normal.x*sign;
                    f[8]+=ds*m.thickness*force_weight*pressure*normal.y*sign;
                };
                deposit(ia,wa,wa,1); deposit(ib,wb,wb,1);
                for (int j=0; j<m.boundary_count; ++j)
                    deposit(m.boundary_index[j],std::abs(master_shape[j])/norm_shape,
                            master_shape[j],-1);
                audit[0]+=ds*m.thickness*m.potential_density(depth);
                audit[1]=std::max(audit[1],depth);
                if (depth>0) audit[2]+=1;
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr,"local_fields: %s\n",error.what());
        return 1;
    }
}
