#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <omp.h>

namespace py = pybind11;

// Função que calcula o campo elétrico
py::array_t<double> calculate_efield_cpp(py::array_t<double> posicoes, 
                                         py::array_t<double> cargas, 
                                         py::array_t<double> ref_pos) {
    
    // Solicita acesso direto à memória (sem cópias) usando proxy unchecked
    // Isso equivale a ler os ponteiros diretos da memória
    auto pos_ptr = posicoes.unchecked<2>(); // Matriz 2D: [átomos][X,Y,Z]
    auto charge_ptr = cargas.unchecked<1>(); // Vetor 1D: [cargas]
    auto ref_ptr = ref_pos.unchecked<1>();   // Vetor 1D: [X,Y,Z]

    int n_atoms = posicoes.shape(0);

    // Aloca a matriz de saída no C++ (que será devolvida ao Python)
    auto result = py::array_t<double>({n_atoms, 3});
    auto res_ptr = result.mutable_unchecked<2>();

    const double k = 8987551792.261173;

    py::gil_scoped_release release;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_atoms; i++) {
        double dx = ref_ptr(0) - pos_ptr(i, 0);
        double dy = ref_ptr(1) - pos_ptr(i, 1);
        double dz = ref_ptr(2) - pos_ptr(i, 2);

        double r2 = dx*dx + dy*dy + dz*dz;
        double r = std::sqrt(r2);

        // Previne divisão por zero (caso o átomo esteja na mesma posição)
        if (r == 0) r = 1e-10; 

        // Cálculo da força eletrostática
        double factor = (k * charge_ptr(i)) / (r2 * r); 
        factor *= 1e-8; // Fator de conversão original do TUPÃ

        // Grava diretamente no bloco de memória de saída
        res_ptr(i, 0) = dx * factor;
        res_ptr(i, 1) = dy * factor;
        res_ptr(i, 2) = dz * factor;
    }

    return result;
}

py::array_t<double> aggregate_residues_cpp(py::array_t<int> res_ids,
                                           py::array_t<double> efs,
                                           int num_unique_res) {
    auto ids_ptr = res_ids.unchecked<1>();
    auto efs_ptr = efs.unchecked<2>();
    int n_atoms = res_ids.shape(0);

    auto result = py::array_t<double>({num_unique_res, 3});
    auto res_ptr = result.mutable_unchecked<2>();

    // Inicializa a matriz com zeros
    for (int i = 0; i < num_unique_res; i++) {
        res_ptr(i, 0) = 0.0;
        res_ptr(i, 1) = 0.0;
        res_ptr(i, 2) = 0.0;
    }

    // Agregação ultrarrápida O(N)
    for (int i = 0; i < n_atoms; i++) {
        int id = ids_ptr(i);
        if (id != -1) {
            res_ptr(id, 0) += efs_ptr(i, 0);
            res_ptr(id, 1) += efs_ptr(i, 1);
            res_ptr(id, 2) += efs_ptr(i, 2);
        }
    }
    return result;
}

// Módulo de exportação. O nome aqui ("tupa_core") deve ser o mesmo do arquivo compilado.
PYBIND11_MODULE(tupa_core, m) {
    m.doc() = "C++ core for heavy operations";
    m.def("calculate_efield", &calculate_efield_cpp, "ef calcs");
    m.def("aggregate_residues", &aggregate_residues_cpp, "residue aggregation");
}