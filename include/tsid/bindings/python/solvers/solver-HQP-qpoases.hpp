
#pragma once

#ifdef QPOASES_FOUND

#include "tsid/bindings/python/fwd.hpp"

#include "tsid/solvers/solver-HQP-qpoases.hpp"
#include "tsid/solvers/solver-HQP-output.hpp"
#include "tsid/solvers/fwd.hpp"
#include "tsid/bindings/python/utils/container.hpp"

namespace tsid {
namespace python {
namespace bp = boost::python;

template <typename Solver>
struct SolverHQPQpoasesPythonVisitor
		: public boost::python::def_visitor<
					SolverHQPQpoasesPythonVisitor<Solver> > {
	template <class PyClass>
	void visit(PyClass& cl) const {
		cl.def(bp::init<const std::string&>((bp::arg("name")),
																				"Default Constructor with name"))
				.def("resize", &SolverHQPQpoasesPythonVisitor::resize,
						 bp::args("n", "neq", "nin"))
				.add_property("ObjVal", &Solver::getObjectiveValue,
											"return obj value")
				.def("solve", &SolverHQPQpoasesPythonVisitor::solve,
						 bp::args("HQPData"))
				.def("solve", &SolverHQPQpoasesPythonVisitor::solver_helper,
						 bp::args("HQPData for Python"));
	}

	static void resize(Solver& self, unsigned int n, unsigned int neq,
										 unsigned int nin) {
		self.resize(n, neq, nin);
	}

	static solvers::HQPOutput solve(Solver& self,
																	const solvers::HQPData& problemData) {
		solvers::HQPOutput output;
		output = self.solve(problemData);
		return output;
	}

	static solvers::HQPOutput solver_helper(Solver& self, HQPDatas& HQPDatas) {
		solvers::HQPOutput output;
		solvers::HQPData& data = HQPDatas.get();
		output = self.solve(data);
		return output;
	}

	static void expose(const std::string& class_name) {
		std::string doc = "Solver HQP qpOASES info.";
		bp::class_<Solver>(class_name.c_str(), doc.c_str(), bp::no_init)
				.def(SolverHQPQpoasesPythonVisitor<Solver>());
	}
};

}  // namespace python
}  // namespace tsid

#endif  // QPOASES_FOUND
