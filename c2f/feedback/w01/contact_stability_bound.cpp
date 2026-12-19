// Reuse the already verified tangent of the native fixed-road interface.
#define main tangent_fixture_main
#include "../FEM/v016_learning/wheel_obstacle_w01/reference_v03/stable_step_v01/contact_tangent.cpp"
#undef main

#include <array>
#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#endif

using Eigenvalues = int (*)(int, char, char, int, double*, int, double*, double*, int);

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("contact_stability_bound contact_deck lapack_dll");
        Eigenvalues eig = nullptr;
#ifdef _WIN32
        _setmode(_fileno(stdin), _O_BINARY);
        _setmode(_fileno(stdout), _O_BINARY);
        const auto library = LoadLibraryA(argv[2]);
        if (!library) throw std::runtime_error("Failed to load the SciPy LAPACK DLL");
        eig = reinterpret_cast<Eigenvalues>(GetProcAddress(library, "scipy_LAPACKE_dsyev_work"));
        if (!eig) throw std::runtime_error("SciPy LAPACKE_dsyev_work is unavailable");
        using SetThreads = void (*)(int);
        const auto set_threads = reinterpret_cast<SetThreads>(GetProcAddress(library, "scipy_openblas_set_num_threads"));
        if (set_threads) set_threads(1);
#else
        throw std::runtime_error("This adapter uses the Windows SciPy LAPACK DLL");
#endif
        int frames, n;
        read_exact(std::cin, &frames, 1);
        read_exact(std::cin, &n, 1);
        if (n != 403 || frames < 1) throw std::runtime_error("Expected native C64R2");
        std::vector<int> ids(n);
        std::vector<double> mass(n), initial(3*n), x;
        read_exact(std::cin, ids.data(), n);
        read_exact(std::cin, mass.data(), n);
        read_exact(std::cin, initial.data(), 3*n);
        x = initial;
        ocb::Model model(argv[1]);
        model.map_nodes(n, ids.data(), initial.data());
        model.factor_mass(mass.data());
        const int width = 2*(model.slave_count-1);
        if (width != 128) throw std::runtime_error("Expected 64 tread nodes in C64R2");
        std::vector<double> positions(width), inverse_sqrt_mass(width);
        std::vector<double> matrix(width*width), values(width), work(3*width);
        std::vector<int> active;
        active.reserve(width);
        for (int i=0; i<width; ++i)
            inverse_sqrt_mass[i] = 1./std::sqrt(mass[model.slave_index[i/2]]);
        for (int frame=0; frame<frames; ++frame) {
            double t;
            read_exact(std::cin, &t, 1);
            read_exact(std::cin, positions.data(), width);
            for (int i=0; i<width; ++i)
                x[3*model.slave_index[i/2]+i%2] = positions[i];
            const auto contact = model.contact(x.data());
            double minimum = 0., maximum = 0.;
            if (contact.active) {
                const auto k = tangent(model, x);
                active.clear();
                for (int i=0; i<width; ++i)
                    for (int j=0; j<width; ++j)
                        if (k.normal[i*width+j] != 0. || k.geometric[i*width+j] != 0.) {
                            active.push_back(i);
                            break;
                        }
                const int dim = static_cast<int>(active.size());
                if (dim) {
                    for (int i=0; i<dim; ++i)
                        for (int j=0; j<=i; ++j) {
                            const int row = active[i], col = active[j], ij = row*width+col;
                            matrix[i+dim*j] = (k.normal[ij]+k.geometric[ij])
                                *inverse_sqrt_mass[row]*inverse_sqrt_mass[col];
                        }
                    if (eig(102, 'N', 'L', dim, matrix.data(), dim, values.data(), work.data(), int(work.size())))
                        throw std::runtime_error("Symmetric contact eigenvalue calculation failed");
                    minimum = std::min(0., values.front());
                    maximum = std::max(0., values[dim-1]);
                }
            }
            const std::array<double, 5> metrics{t, contact.maximum_penetration,
                                               double(contact.active), minimum, maximum};
            put(std::cout, metrics.data(), metrics.size());
            if (frame%1024==0) std::cout.flush();
        }
        if (!std::cout) throw std::runtime_error("Could not write contact stability trace");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
