// Checks the geometry and the solver against what must be true of them.

#include <perforation/perforation.h>

#include <algorithm>
#include <cstdio>
#include <map>

using namespace perforation;

class Checks final {
public:
	void expect(bool good, const char* what) {
		std::printf("%s  %s\n", good ? "ok    " : "FAILED", what);
		this->failures += good ? 0 : 1;
	}

	int failures = 0;
};

int main() {
	Checks checks;
	TetrahedralMesh bar;
	BoxMesh::make({1.0, 0.25, 0.25}, {8, 2, 2}, bar);
	checks.expect(std::abs(MeshGeometry::getVolume(bar.nodes, bar.tetrahedra) - 0.0625) < 1e-12, "the box fills its volume");

	RealArray insets;
	for ( std::size_t t = 0; t < bar.tetrahedra.size(); t++ ) insets.push_back(t % 7 == 0 ? 1.0 : 0.1 + 0.8 * static_cast<Real>((t * 37) % 100) / 100);
	PerforatedMesh result;
	checks.expect(Perforator::perforate(bar, insets, result), "a mix of open and solid tetrahedra can be perforated");
	const bool positive = std::all_of(result.pieces.begin(), result.pieces.end(), [&result](const Tetrahedron& t) { return MeshGeometry::getVolume(result.nodes, t) > 0; });
	checks.expect(positive, "every piece has a positive volume");

	// Each edge of a closed surface is walked as often one way as the other.
	std::map<std::pair<Index, Index>, int> edges;
	Real enclosed = 0;
	for ( const Triangle& t : result.surface ) {
		for ( std::size_t k = 0; k < 3; k++ ) {
			edges[{t[k], t[(k + 1) % 3]}]++;
			edges[{t[(k + 1) % 3], t[k]}]--;
		}
		enclosed += result.nodes[t[0]].dot(result.nodes[t[1]].cross(result.nodes[t[2]])) / 6;
	}
	checks.expect(std::all_of(edges.begin(), edges.end(), [](const auto& edge) { return edge.second == 0; }), "the surface is closed");
	checks.expect(std::abs(enclosed - MeshGeometry::getVolume(result.nodes, result.pieces)) < 1e-12, "the surface encloses exactly the pieces");

	checks.expect(Perforator::perforate(bar, RealArray(bar.tetrahedra.size(), 0.4), result) && result.pieces.size() == 22 * bar.tetrahedra.size(), "an open tetrahedron becomes 22 pieces");
	checks.expect(!Perforator::perforate(bar, RealArray(3, 0.4), result), "a wrong number of insets is refused");

	// A quarter turn of the whole body.
	ElasticBody body;
	body.create(bar.nodes, bar.tetrahedra, {}, {});
	VertexArray turned;
	for ( const Vector3r& n : bar.nodes ) turned.push_back({-n.y + 3, n.x, n.z});
	const RealArray still = body.getStresses(turned);
	checks.expect(*std::max_element(still.begin(), still.end()) < 1e-6, "turning the whole body causes no stress");

	// A cantilever against beam theory: PL^3 / 3EI + PL / kGA.
	TetrahedralMesh beam;
	BoxMesh::make({1.0, 0.2, 0.2}, {30, 6, 6}, beam);
	IndexArray clamped, tip;
	for ( Index i = 0; i < beam.nodes.size(); i++ ) {
		if ( beam.nodes[i].x < 1e-9 ) clamped.push_back(i);
		if ( beam.nodes[i].x > 1 - 1e-9 ) tip.push_back(i);
	}
	VertexArray forces(beam.nodes.size()), positions = beam.nodes;
	for ( const Index i : tip ) forces[i].y = -1.0 / static_cast<Real>(tip.size());
	body.create(beam.nodes, beam.tetrahedra, clamped, {1e7, 0.3, 1000});
	const bool settled = body.solve(forces, positions);
	Real drop = 0;
	for ( const Index i : tip ) drop += (beam.nodes[i].y - positions[i].y) / static_cast<Real>(tip.size());
	const Real theory = 1 / (3 * 1e7 * 0.2 * 0.2 * 0.2 * 0.2 / 12) + 1 / (5.0 / 6 * 1e7 / 2.6 * 0.04);
	checks.expect(settled && drop > 0.9 * theory && drop < 1.01 * theory, "a cantilever bends as beam theory says, within 10%");

	// Free fall: after k backward Euler steps of length h, a body has dropped g h^2 k (k + 1) / 2.
	body.create(bar.nodes, bar.tetrahedra, {}, {});
	positions = bar.nodes;
	VertexArray velocities(bar.nodes.size()), weight(bar.nodes.size());
	for ( std::size_t i = 0; i < weight.size(); i++ ) weight[i].y = -9.81 * body.getMasses()[i];
	bool moved = true;
	for ( int k = 0; k < 10; k++ ) moved = body.step(weight, 0.01, positions, velocities) && moved;
	checks.expect(moved && std::abs(bar.nodes[0].y - positions[0].y - 9.81 * 1e-4 * 55) < 1e-8, "a body falls freely");

	return checks.failures;
}
