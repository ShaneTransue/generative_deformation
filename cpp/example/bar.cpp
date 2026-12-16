// Perforates a bar, dense at its clamped end and open at the other, writes it for printing, and hangs a weight on it.

#include <perforation/perforation.h>

#include <algorithm>
#include <cstdio>

using namespace perforation;

int main() {
	const Vector3r size{0.045, 0.02, 0.02};		// meters
	TetrahedralMesh bar;
	if ( !BoxMesh::make(size, {8, 4, 4}, bar) ) return 1;

	RealArray insets;
	for ( const Tetrahedron& t : bar.tetrahedra ) {
		const Real along = (bar.nodes[t[0]].x + bar.nodes[t[1]].x + bar.nodes[t[2]].x + bar.nodes[t[3]].x) / (4 * size.x);
		insets.push_back(0.8 - 0.5 * along);
	}

	PerforatedMesh result;
	if ( !Perforator::perforate(bar, insets, result) || !MeshFile::writeObj("bar.obj", result.nodes, result.surface) ) return 1;
	std::printf("%zu tetrahedra -> %zu pieces, %zu triangles in bar.obj, %.0f%% of the volume kept\n", bar.tetrahedra.size(), result.pieces.size(),
		result.surface.size(), 100 * MeshGeometry::getVolume(result.nodes, result.pieces) / (size.x * size.y * size.z));

	// The input nodes come first, so the ends are easy to find.
	IndexArray clamped, tip;
	for ( Index i = 0; i < bar.nodes.size(); i++ ) {
		if ( bar.nodes[i].x < 1e-9 ) clamped.push_back(i);
		if ( bar.nodes[i].x > size.x - 1e-9 ) tip.push_back(i);
	}
	VertexArray forces(result.nodes.size());
	for ( const Index i : tip ) forces[i].y = -0.2 * 9.81 / static_cast<Real>(tip.size());		// 200 grams

	ElasticBody body;
	VertexArray positions = result.nodes;
	if ( !body.create(result.nodes, result.pieces, clamped, {3e6, 0.4, 1100}) || !body.solve(forces, positions) ) return 1;

	Real drop = 0;
	for ( const Index i : tip ) drop += (result.nodes[i].y - positions[i].y) / static_cast<Real>(tip.size());
	const RealArray stresses = body.getStresses(positions);
	std::printf("200 g bends the tip by %.3f mm, peak von Mises stress %.4f MPa\n", drop * 1000, *std::max_element(stresses.begin(), stresses.end()) / 1e6);
	return 0;
}
