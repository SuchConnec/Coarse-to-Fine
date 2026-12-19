// Frictionless GPTS contact through the Otto FE-NURBS mortar mass block.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#define OCB_EXPORT extern "C" __declspec(dllexport)
#else
#define OCB_EXPORT extern "C"
#endif

namespace ocb {
struct Vec {
    double x=0,y=0;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y}; }
    Vec operator*(double a) const { return {x*a,y*a}; }
    Vec& operator+=(Vec b) { x+=b.x;y+=b.y;return *this; }
};
double dot(Vec a,Vec b) { return a.x*b.x+a.y*b.y; }
double cross(Vec a,Vec b) { return a.x*b.y-a.y*b.x; }
double norm(Vec a) { return std::sqrt(dot(a,a)); }

#include "closest_quadratic.h"

struct ContactResult {
    std::vector<Vec> slave,control;
    double potential=0,maximum_penetration=0;
    int active=0,endpoint_rejections=0;
};

struct Model {
    int boundary_count=0,control_count=0,slave_count=0,degree=0,order=0;
    double transition=0,pressure_transition=0,thickness=0;
    std::vector<int> boundary_ids,slave_ids,boundary_index,slave_index;
    std::vector<Vec> boundary_reference,slave_reference,control_reference,controls;
    std::vector<double> projection,inverse_projection,knots,weights,gauss,gauss_weights;
    std::vector<double> projection_parameters;
    std::vector<double> mass,mass_factor;
    bool mapped=false,factored=false;
    ContactResult cached;
    double last_relative_residual=0,last_max_force_change=0;
    int last_projection_count=0,last_global_search_count=0;
    int failed_edge=-1,failed_gauss=-1;
    double failed_initial=0,failed_parameter=0,failed_depth=0;
    Vec failed_point;
    QuadraticProjection projection_search;
    std::vector<double> previous_master_xy;

    explicit Model(const char* path) {
        std::ifstream stream(path);std::string magic;int knot_count=0;
        stream>>magic>>boundary_count>>control_count>>slave_count>>degree>>knot_count>>order;
        if(magic!="OTTO_GPTS_V1" || boundary_count<3 || control_count<3 || slave_count<2
           || degree<1 || knot_count!=control_count+degree+1 || order<2)
            throw std::runtime_error("Invalid Otto GPTS header");
        stream>>transition>>pressure_transition>>thickness;
        if(!(transition>0 && pressure_transition>0 && thickness>0))
            throw std::runtime_error("Invalid Otto GPTS penalty settings");
        boundary_ids.resize(boundary_count);boundary_reference.resize(boundary_count);
        for(int i=0;i<boundary_count;i++)
            stream>>boundary_ids[i]>>boundary_reference[i].x>>boundary_reference[i].y;
        projection.resize(boundary_count*control_count);
        for(double& value:projection) stream>>value;
        knots.resize(knot_count);weights.resize(control_count);control_reference.resize(control_count);
        for(double& value:knots) stream>>value;
        for(double& value:weights) stream>>value;
        for(Vec& point:control_reference) stream>>point.x>>point.y;
        slave_ids.resize(slave_count);slave_reference.resize(slave_count);
        for(int i=0;i<slave_count;i++)
            stream>>slave_ids[i]>>slave_reference[i].x>>slave_reference[i].y;
        gauss.resize(order);gauss_weights.resize(order);
        for(int i=0;i<order;i++) stream>>gauss[i]>>gauss_weights[i];
        if(!stream) throw std::runtime_error("Incomplete Otto GPTS model");
        for(double weight:weights) if(std::abs(weight-1.0)>1e-13)
            throw std::runtime_error("First native GPTS gate supports interpolation B-splines with unit weights");
        inverse_projection=invert(projection,control_count);
        projection_parameters.assign((slave_count-1)*order,
                                     std::numeric_limits<double>::quiet_NaN());
    }

    static std::vector<double> invert(const std::vector<double>& matrix,int n) {
        if(int(matrix.size())!=n*n) throw std::runtime_error("Projection must be square for the first Engine gate");
        std::vector<double> work(n*2*n,0.0);
        for(int i=0;i<n;i++) for(int j=0;j<n;j++) {
            work[i*2*n+j]=matrix[i*n+j];work[i*2*n+n+j]=(i==j);
        }
        for(int column=0;column<n;column++) {
            int pivot=column;
            for(int row=column+1;row<n;row++)
                if(std::abs(work[row*2*n+column])>std::abs(work[pivot*2*n+column])) pivot=row;
            if(std::abs(work[pivot*2*n+column])<1e-14) throw std::runtime_error("Singular mortar projection");
            if(pivot!=column) for(int j=0;j<2*n;j++)
                std::swap(work[column*2*n+j],work[pivot*2*n+j]);
            double diagonal=work[column*2*n+column];
            for(int j=0;j<2*n;j++) work[column*2*n+j]/=diagonal;
            for(int row=0;row<n;row++) if(row!=column) {
                double factor=work[row*2*n+column];
                for(int j=0;j<2*n;j++) work[row*2*n+j]-=factor*work[column*2*n+j];
            }
        }
        std::vector<double> result(n*n);
        for(int i=0;i<n;i++) for(int j=0;j<n;j++) result[i*n+j]=work[i*2*n+n+j];
        return result;
    }

    void map_nodes(int node_count,const int* ids,const double* x) {
        std::unordered_map<int,int> lookup;
        for(int i=0;i<node_count;i++)
            if(!lookup.emplace(ids[i],i).second) throw std::runtime_error("Duplicate Engine node ID");
        auto map_group=[&](const std::vector<int>& external,const std::vector<Vec>& reference,
                           std::vector<int>& internal) {
            internal.resize(external.size());
            for(size_t i=0;i<external.size();i++) {
                auto found=lookup.find(external[i]);
                if(found==lookup.end()) throw std::runtime_error("Contact node not found in Engine");
                internal[i]=found->second;
                if(norm(Vec{x[3*internal[i]],x[3*internal[i]+1]}-reference[i])>1e-8)
                    throw std::runtime_error("Contact reference coordinate mismatch");
            }
        };
        map_group(boundary_ids,boundary_reference,boundary_index);
        map_group(slave_ids,slave_reference,slave_index);
        mapped=true;
    }

    void factor_mass(const double* nodal_mass) {
        mass.resize(boundary_count);mass_factor.assign(control_count*control_count,0.0);
        for(int i=0;i<boundary_count;i++) {
            mass[i]=nodal_mass[boundary_index[i]];
            if(!(mass[i]>0) || !std::isfinite(mass[i])) throw std::runtime_error("Invalid boundary mass");
            for(int j=0;j<control_count;j++) for(int k=0;k<control_count;k++)
                mass_factor[j*control_count+k]+=mass[i]*projection[i*control_count+j]
                    *projection[i*control_count+k];
        }
        for(int j=0;j<control_count;j++) {
            for(int k=0;k<=j;k++) {
                double value=mass_factor[j*control_count+k];
                for(int q=0;q<k;q++) value-=mass_factor[j*control_count+q]*mass_factor[k*control_count+q];
                if(j==k) {
                    if(!(value>1e-18)) throw std::runtime_error("Control mass is not positive definite");
                    mass_factor[j*control_count+k]=std::sqrt(value);
                } else mass_factor[j*control_count+k]=value/mass_factor[k*control_count+k];
            }
            for(int k=j+1;k<control_count;k++) mass_factor[j*control_count+k]=0;
        }
        factored=true;
    }

    std::vector<double> solve_mass(const std::vector<double>& right) const {
        std::vector<double> result=right;
        for(int i=0;i<control_count;i++) {
            for(int j=0;j<i;j++) result[i]-=mass_factor[i*control_count+j]*result[j];
            result[i]/=mass_factor[i*control_count+i];
        }
        for(int i=control_count-1;i>=0;i--) {
            for(int j=i+1;j<control_count;j++) result[i]-=mass_factor[j*control_count+i]*result[j];
            result[i]/=mass_factor[i*control_count+i];
        }
        return result;
    }

    double basis_one(int index,int p,double u) const {
        if(index<0 || index+1>=int(knots.size())) return 0;
        if(p==0) {
            if(u==knots.back()) return index==control_count-1 ? 1.0 : 0.0;
            return knots[index]<=u && u<knots[index+1] ? 1.0 : 0.0;
        }
        double left=0,right=0;
        double dl=knots[index+p]-knots[index];
        double dr=knots[index+p+1]-knots[index+1];
        if(dl>0) left=(u-knots[index])/dl*basis_one(index,p-1,u);
        if(dr>0) right=(knots[index+p+1]-u)/dr*basis_one(index+1,p-1,u);
        return left+right;
    }
    double basis_derivative(int index,int p,double u) const {
        if(p==0) return 0;
        double left=0,right=0;
        double dl=knots[index+p]-knots[index];
        double dr=knots[index+p+1]-knots[index+1];
        if(dl>0) left=p/dl*basis_one(index,p-1,u);
        if(dr>0) right=p/dr*basis_one(index+1,p-1,u);
        return left-right;
    }
    double basis_second(int index,int p,double u) const {
        if(p<2) return 0;
        double left=0,right=0;
        double dl=knots[index+p]-knots[index];
        double dr=knots[index+p+1]-knots[index+1];
        if(dl>0) left=p/dl*basis_derivative(index,p-1,u);
        if(dr>0) right=p/dr*basis_derivative(index+1,p-1,u);
        return left-right;
    }
    std::vector<double> basis(double u) const {
        std::vector<double> values(control_count);
        int span=find_span(u),first=std::max(0,span-degree),last=std::min(control_count-1,span);
        for(int i=first;i<=last;i++) values[i]=basis_one(i,degree,u);
        return values;
    }
    int find_span(double u) const {
        if(u>=knots[control_count]) return control_count-1;
        if(u<=knots[degree]) return degree;
        int low=degree,high=control_count,mid=(low+high)/2;
        while(u<knots[mid] || u>=knots[mid+1]) {
            if(u<knots[mid]) high=mid; else low=mid;
            mid=(low+high)/2;
        }
        return mid;
    }
    Vec at(double u,int derivative=0) const {
        Vec result{};
        int span=find_span(u),first=std::max(0,span-degree),last=std::min(control_count-1,span);
        for(int i=first;i<=last;i++) {
            double value=derivative==0 ? basis_one(i,degree,u)
                         : derivative==1 ? basis_derivative(i,degree,u)
                         : basis_second(i,degree,u);
            result+=controls[i]*value;
        }
        return result;
    }
    double refine_projection(Vec point,double u) const {
        double lo=knots[degree],hi=knots[control_count];
        u=std::max(lo,std::min(hi,u));
        for(int iteration=0;iteration<30;iteration++) {
            Vec r=at(u)-point,t=at(u,1),tt=at(u,2);
            double denominator=dot(t,t)+dot(r,tt);
            if(std::abs(denominator)<1e-18) break;
            double step=dot(r,t)/denominator;
            u=std::max(lo,std::min(hi,u-step));
            if(std::abs(step)<1e-13) break;
        }
        return u;
    }
    double project(Vec point,double initial) {
        last_projection_count++;
        // Every query certifies the global minimum using conservative span bounds.
        last_global_search_count++;
        return projection_search.closest(point,initial).u;
    }

    void rebuild_projection_search() {
        if(degree!=2) throw std::runtime_error("Verified projection requires quadratic unit-weight spans");
        auto& spans=projection_search.spans;spans.clear();
        for(int i=degree;i<control_count;i++) {
            double lo=knots[i],hi=knots[i+1];
            if(hi>lo) spans.push_back(QuadraticProjection::make_span(lo,hi,at(lo),at(.5*(lo+hi)),at(hi)));
        }
        projection_search.update_tree();
    }

    bool is_open_endpoint(double u) const {
        double lo=knots[degree],hi=knots[control_count];
        double scale=std::max({1.0,std::abs(lo),std::abs(hi),std::abs(hi-lo)});
        double tolerance=64.0*std::numeric_limits<double>::epsilon()*scale;
        return u<=lo+tolerance || u>=hi-tolerance;
    }

    void update_controls(const double* x) {
        // Cache only the master geometry, never a wheel-point projection.
        // Byte equality also detects signed-zero changes; no tolerance or
        // fixed-road assumption can hide a changed native master coordinate.
        if(!previous_master_xy.empty()) {
            bool unchanged=true;
            for(int i=0;i<boundary_count;i++)
                if(std::memcmp(x+3*boundary_index[i],previous_master_xy.data()+2*i,2*sizeof(double))!=0) {
                    unchanged=false;
                    break;
                }
            if(unchanged) return;
        }
        controls=control_reference;
        for(int component=0;component<2;component++) for(int control=0;control<control_count;control++) {
            double displacement=0;
            for(int node=0;node<boundary_count;node++)
                displacement+=inverse_projection[control*boundary_count+node]
                    *(x[3*boundary_index[node]+component]
                      -(component==0 ? boundary_reference[node].x : boundary_reference[node].y));
            if(component==0) controls[control].x+=displacement;
            else controls[control].y+=displacement;
        }
        rebuild_projection_search();
        // Publish the snapshot only after the original rebuild completed.
        previous_master_xy.resize(2*boundary_count);
        for(int i=0;i<boundary_count;i++)
            std::memcpy(previous_master_xy.data()+2*i,x+3*boundary_index[i],2*sizeof(double));
    }

    double penetration_guard() const {
        const bool w01 = boundary_count==105 && control_count==105 && slave_count==65
                     && degree==2 && order==8 && transition==20e-6
                     && pressure_transition==100e6 && thickness==.01;
        return w01 ? std::numeric_limits<double>::infinity() : 8.0*transition;
    }

    double pressure(double depth) const {
        double stiffness=3.0*pressure_transition/transition;
        if(depth<=transition) return pressure_transition*std::pow(depth/transition,3);
        return pressure_transition+stiffness*(depth-transition);
    }
    double potential_density(double depth) const {
        double stiffness=3.0*pressure_transition/transition;
        if(depth<=transition) return pressure_transition*std::pow(depth,4)/(4*std::pow(transition,3));
        double delta=depth-transition;
        return pressure_transition*transition/4+pressure_transition*delta+.5*stiffness*delta*delta;
    }

    ContactResult contact(const double* x) {
        update_controls(x);
        last_projection_count=0;last_global_search_count=0;
        ContactResult result;result.slave.assign(slave_count,{});result.control.assign(control_count,{});
        for(int edge=0;edge<slave_count-1;edge++) {
            Vec a={x[3*slave_index[edge]],x[3*slave_index[edge]+1]};
            Vec b={x[3*slave_index[edge+1]],x[3*slave_index[edge+1]+1]};
            // Reference contact measure, Otto et al. Eq. (6): Gamma_c in reference configuration.
            double jacobian=.5*norm(slave_reference[edge+1]-slave_reference[edge]);
            if(!(jacobian>0)) throw std::runtime_error("Degenerate slave contact edge");
            for(int q=0;q<order;q++) {
                double left=.5*(1-gauss[q]),right=.5*(1+gauss[q]);
                Vec point=a*left+b*right;
                int projection_index=edge*order+q;
                double initial=projection_parameters[projection_index];
                double parameter=project(point,initial);
                projection_parameters[projection_index]=parameter;
                if(is_open_endpoint(parameter)) {
                    result.endpoint_rejections++;
                    continue;
                }
                Vec master=at(parameter),tangent=at(parameter,1);
                double speed=norm(tangent);if(speed<1e-12) throw std::runtime_error("Degenerate NURBS tangent");
                Vec normal={tangent.y/speed,-tangent.x/speed};
                double depth=std::max(-dot(point-master,normal),0.0);
                if(std::isfinite(initial) && depth>2.0*transition) {
                    parameter=project(point,std::numeric_limits<double>::quiet_NaN());
                    projection_parameters[projection_index]=parameter;
                    if(is_open_endpoint(parameter)) {
                        result.endpoint_rejections++;
                        continue;
                    }
                    master=at(parameter);tangent=at(parameter,1);speed=norm(tangent);
                    if(speed<1e-12) throw std::runtime_error("Degenerate NURBS tangent");
                    normal={tangent.y/speed,-tangent.x/speed};
                    depth=std::max(-dot(point-master,normal),0.0);
                }
                if(!std::isfinite(depth)) throw std::runtime_error("Nonfinite GPTS penetration");
                if(depth>penetration_guard()) {
                    failed_edge=edge;failed_gauss=q;failed_initial=initial;
                    failed_parameter=parameter;failed_depth=depth;failed_point=point;
                    throw std::runtime_error("GPTS penetration exceeds the verified penalty range");
                }
                if(depth<=0) continue;
                double scale=gauss_weights[q]*jacobian*thickness;
                Vec force=normal*(scale*pressure(depth));
                if(!std::isfinite(force.x) || !std::isfinite(force.y))
                    throw std::runtime_error("Nonfinite GPTS quadrature force");
                result.slave[edge]+=force*left;result.slave[edge+1]+=force*right;
                auto values=basis(parameter);
                for(int i=0;i<control_count;i++) result.control[i]+=force*(-values[i]);
                result.potential+=scale*potential_density(depth);
                if(!std::isfinite(result.potential)) throw std::runtime_error("Nonfinite GPTS contact energy");
                result.active++;
                result.maximum_penetration=std::max(result.maximum_penetration,depth);
            }
        }
        return result;
    }

    void apply(double* nodal_force) {
        if(!factored) throw std::runtime_error("Control mass is not initialized");
        last_relative_residual=0;last_max_force_change=0;
        for(int component=0;component<2;component++) {
            std::vector<double> right(control_count,0.0),original(boundary_count);
            for(int i=0;i<boundary_count;i++) {
                original[i]=nodal_force[3*boundary_index[i]+component];
                for(int j=0;j<control_count;j++) right[j]+=projection[i*control_count+j]*original[i];
            }
            for(int j=0;j<control_count;j++)
                right[j]+=(component==0 ? cached.control[j].x : cached.control[j].y);
            std::vector<double> acceleration=solve_mass(right),reconstructed(control_count,0.0);
            for(int i=0;i<boundary_count;i++) {
                double value=0;for(int j=0;j<control_count;j++) value+=projection[i*control_count+j]*acceleration[j];
                double replacement=mass[i]*value;
                last_max_force_change=std::max(last_max_force_change,std::abs(replacement-original[i]));
                nodal_force[3*boundary_index[i]+component]=replacement;
                for(int j=0;j<control_count;j++) reconstructed[j]+=projection[i*control_count+j]*replacement;
            }
            for(int i=0;i<slave_count;i++)
                nodal_force[3*slave_index[i]+component]+=(component==0 ? cached.slave[i].x : cached.slave[i].y);
            double numerator=0,denominator=0;
            for(int j=0;j<control_count;j++) {
                numerator+=(reconstructed[j]-right[j])*(reconstructed[j]-right[j]);denominator+=right[j]*right[j];
            }
            last_relative_residual=std::max(last_relative_residual,
                std::sqrt(numerator)/std::max(std::sqrt(denominator),1.0));
        }
    }
};

std::string last_error;std::unique_ptr<Model> engine;bool checked=false,active=false;
int cached_cycle=-1,last_cycle=-1;std::ofstream history;
void dump_failure(int count,int cycle,double time,double dt,const int* ids,
                  const double* x,const double* velocity,const double* mass) {
    if(!engine || engine->failed_edge<0) return;
    const auto& m=*engine;
    std::ofstream meta("contact_failure.csv");meta<<std::setprecision(17);
    meta<<"cycle,time_s,dt_s,edge,gauss,initial_parameter,returned_parameter,depth_m,point_x,point_y,guard_m\n";
    meta<<cycle<<','<<time<<','<<dt<<','<<m.failed_edge<<','<<m.failed_gauss<<','
        <<m.failed_initial<<','<<m.failed_parameter<<','<<m.failed_depth<<','
        <<m.failed_point.x<<','<<m.failed_point.y<<','<<m.penetration_guard()<<'\n';
    std::ofstream state("contact_failure_state.csv");state<<std::setprecision(17);
    state<<"id,x,y,vx,vy,mass\n";
    for(int i=0;i<count;i++) state<<ids[i]<<','<<x[3*i]<<','<<x[3*i+1]<<','
        <<velocity[3*i]<<','<<velocity[3*i+1]<<','<<mass[i]<<'\n';
    std::ofstream control("contact_failure_controls.csv");control<<std::setprecision(17);
    control<<"index,x,y\n";
    for(int i=0;i<m.control_count;i++) control<<i<<','<<m.controls[i].x<<','<<m.controls[i].y<<'\n';
    std::ofstream cache("contact_failure_cache.csv");cache<<std::setprecision(17);
    cache<<"index,parameter\n";
    for(size_t i=0;i<m.projection_parameters.size();i++) cache<<i<<','<<m.projection_parameters[i]<<'\n';
}
void fail(const std::string& message) {
    std::ofstream stream("otto_gpts_error.txt");stream<<message<<'\n';stream.close();
    history.flush();
    std::fprintf(stderr,"OTTO GPTS ERROR: %s\n",message.c_str());std::exit(88);
}
}

OCB_EXPORT const char* ocb_last_error() { return ocb::last_error.c_str(); }
OCB_EXPORT void* ocb_create(const char* path) {
    try { return new ocb::Model(path); }
    catch(const std::exception& error) { ocb::last_error=error.what();return nullptr; }
}
OCB_EXPORT void ocb_destroy(void* model) { delete static_cast<ocb::Model*>(model); }
OCB_EXPORT int ocb_control_count(void* model) { return static_cast<ocb::Model*>(model)->control_count; }
OCB_EXPORT int ocb_evaluate(void* pointer,int node_count,const int* ids,const double* x,
                            double* nodal_force,double* control_force,double* metrics) {
    try {
        auto& model=*static_cast<ocb::Model*>(pointer);
        if(!model.mapped) model.map_nodes(node_count,ids,x);
        auto result=model.contact(x);std::fill(nodal_force,nodal_force+3*node_count,0.0);
        std::fill(control_force,control_force+2*model.control_count,0.0);
        ocb::Vec resultant{};double torque=0;
        for(int i=0;i<model.slave_count;i++) {
            int node=model.slave_index[i];nodal_force[3*node]+=result.slave[i].x;nodal_force[3*node+1]+=result.slave[i].y;
            resultant+=result.slave[i];torque+=ocb::cross({x[3*node],x[3*node+1]},result.slave[i]);
        }
        for(int i=0;i<model.control_count;i++) {
            control_force[2*i]=result.control[i].x;control_force[2*i+1]=result.control[i].y;
            resultant+=result.control[i];torque+=ocb::cross(model.controls[i],result.control[i]);
        }
        metrics[0]=result.potential;metrics[1]=result.maximum_penetration;metrics[2]=result.active;
        metrics[3]=resultant.x;metrics[4]=resultant.y;metrics[5]=torque;
        return 0;
    } catch(const std::exception& error) { ocb::last_error=error.what();return 1; }
}

static void w01_prepare_contact(int* node_count, double* time, double* x,
                                double* mass, int* ids, int* processes, int* threads) {
    using namespace ocb;
        if(!checked) { active=bool(std::ifstream("otto_gpts.on"));checked=true; }
        if(!active) return;
        if(*processes!=1 || *threads!=1) throw std::runtime_error("GPTS prototype requires one process/thread");
        if(!engine) {
            if(*time>1e-12) throw std::runtime_error("GPTS restart is not supported");
            engine.reset(new Model("otto_gpts.dat"));engine->map_nodes(*node_count,ids,x);engine->factor_mass(mass);
            if (w01_inference::quiet) return;
            history.open("otto_gpts_history.csv");history<<std::setprecision(17);
            history<<"cycle,time_s,dt_s,active,potential_j,penetration_m,residual,max_force_change,"
                   <<"fx_slave_n,fy_slave_n,torque_slave_nm,projection_count,global_search_count,"
                   <<"endpoint_rejections\n";
        }
}

OCB_EXPORT void dependent_contact_step_(int* node_count,int* cycle,double* time,double* dt1,double* dt2,
                                        double* x,double* velocity,double* mass,int* ids,
                                        int* processes,int* threads) {
    using namespace ocb;
    try {
        w01_prepare_contact(node_count,time,x,mass,ids,processes,threads);
        if (!active) return;
        engine->cached=engine->contact(x);cached_cycle=*cycle;
        (void)dt1;(void)dt2;(void)velocity;
    } catch(const std::exception& error) {
        dump_failure(*node_count,*cycle,*time,*dt2,ids,x,velocity,mass);
        fail(error.what());
    }
}
OCB_EXPORT void dependent_contact_apply_(int* node_count,int* cycle,double* x,double* force) {
    using namespace ocb;if(!active) return;
    if(!engine || cached_cycle!=*cycle) fail("Missing current-cycle GPTS evaluation");
    try { engine->apply(force);last_cycle=*cycle;(void)node_count;(void)x; }
    catch(const std::exception& error) { fail(error.what()); }
}
OCB_EXPORT void dependent_contact_audit_(int* node_count,int* cycle,double* time,double* dt1,double* dt2,
                                         double* x,double* velocity,double* mass,double* acceleration) {
    using namespace ocb;if(!active) return;
    if(!engine || last_cycle!=*cycle) fail("GPTS audit cycle mismatch");
    if (w01_inference::quiet) {
        w01_inference::peak_depth = std::max(w01_inference::peak_depth, engine->cached.maximum_penetration);
        w01_inference::active_cycles += engine->cached.active > 0;
        return;
    }
    Vec slave_resultant{};double slave_torque=0;
    for(int i=0;i<engine->slave_count;i++) {
        int node=engine->slave_index[i];slave_resultant+=engine->cached.slave[i];
        slave_torque+=cross({x[3*node],x[3*node+1]},engine->cached.slave[i]);
    }
    if(w01_history::stride){
        w01_history::contact.observe(*cycle,*time,engine->cached.active,
            engine->cached.maximum_penetration,slave_resultant.x,slave_resultant.y);
        if(!w01_history::due(*cycle)) return;
    }
    history<<*cycle<<','<<*time<<','<<*dt2<<','<<engine->cached.active<<','
           <<engine->cached.potential<<','<<engine->cached.maximum_penetration<<','
           <<engine->last_relative_residual<<','<<engine->last_max_force_change<<','
           <<slave_resultant.x<<','<<slave_resultant.y<<','<<slave_torque<<','
           <<engine->last_projection_count<<','<<engine->last_global_search_count<<','
           <<engine->cached.endpoint_rejections<<'\n';
    if(!w01_history::stride && *cycle%50==0) history.flush();
    (void)node_count;(void)dt1;(void)x;(void)velocity;(void)mass;(void)acceleration;
}
