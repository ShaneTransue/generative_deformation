#pragma once

#include "Types.h"

#include <algorithm>
#include <utility>

namespace perforation {

/**
 * TetrahedralMesh - Nodes, and the four nodes of every tetrahedron.
 */
struct TetrahedralMesh {
	VertexArray nodes;
	TetrahedronArray tetrahedra;
};

/**
 * MeshGeometry - Volumes, orientation and the outside of tetrahedral meshes.
 */
class MeshGeometry final {
public:
	// The corners of face i, which is opposite corner i, facing out.
	static constexpr std::array<std::array<int, 3>, 4> faces{{{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}}};

	static Real getVolume(const VertexArray& nodes, const Tetrahedron& t) {
		const Vector3r& a = nodes[t[0]];
		return (nodes[t[1]] - a).cross(nodes[t[2]] - a).dot(nodes[t[3]] - a) / Real(6);
	}

	static Real getVolume(const VertexArray& nodes, const TetrahedronArray& tetrahedra) {
		Real total = 0;
		for ( const Tetrahedron& t : tetrahedra ) total += MeshGeometry::getVolume(nodes, t);
		return total;
	}

	// Swaps two corners of every tetrahedron whose volume is negative.
	static void orient(const VertexArray& nodes, TetrahedronArray& tetrahedra) {
		for ( Tetrahedron& t : tetrahedra ) {
			if ( MeshGeometry::getVolume(nodes, t) < Real(0) ) std::swap(t[0], t[1]);
		}
	}

	// The faces that belong to only one tetrahedron, facing out.
	static TriangleArray getSurface(const TetrahedronArray& tetrahedra) {
		std::vector<std::pair<Triangle, Triangle>> sides;		// sorted corners, and as they face out
		sides.reserve(tetrahedra.size() * 4);
		for ( const Tetrahedron& t : tetrahedra ) {
			for ( const std::array<int, 3>& face : MeshGeometry::faces ) {
				const Triangle side{t[face[0]], t[face[1]], t[face[2]]};
				Triangle key = side;
				std::sort(key.begin(), key.end());
				sides.emplace_back(key, side);
			}
		}
		std::sort(sides.begin(), sides.end());

		TriangleArray surface;
		for ( std::size_t i = 0; i < sides.size(); ) {
			std::size_t next = i + 1;
			while ( next < sides.size() && sides[next].first == sides[i].first ) next++;
			if ( next == i + 1 ) surface.push_back(sides[i].second);
			i = next;
		}
		return surface;
	}
};

/**
 * BoxMesh - A box split into cells of 5 tetrahedra each, mirrored between neighbors so that their faces match.
 */
class BoxMesh final {
public:
	static bool make(const Vector3r& size, const std::array<Index, 3>& cells, TetrahedralMesh& mesh) {
		if ( cells[0] == 0 || cells[1] == 0 || cells[2] == 0 ) return false;
		const Index ny = cells[1] + 1, nz = cells[2] + 1;
		mesh.nodes.clear();
		mesh.tetrahedra.clear();

		for ( Index i = 0; i <= cells[0]; i++ ) {
			for ( Index j = 0; j <= cells[1]; j++ ) {
				for ( Index k = 0; k <= cells[2]; k++ ) mesh.nodes.push_back({size.x * i / cells[0], size.y * j / cells[1], size.z * k / cells[2]});
			}
		}

		static constexpr std::array<std::array<int, 4>, 5> split{{{0, 3, 5, 6}, {1, 0, 3, 5}, {2, 0, 3, 6}, {4, 0, 5, 6}, {7, 3, 5, 6}}};
		for ( Index i = 0; i < cells[0]; i++ ) {
			for ( Index j = 0; j < cells[1]; j++ ) {
				for ( Index k = 0; k < cells[2]; k++ ) {
					std::array<Index, 8> corner{};
					for ( Index c = 0; c < 8; c++ ) {
						const Index x = i + (((c >> 2) & 1) ^ (1 - i % 2));
						const Index y = j + (((c >> 1) & 1) ^ (1 - j % 2));
						const Index z = k + ((c & 1) ^ (1 - k % 2));
						corner[c] = (x * ny + y) * nz + z;
					}
					for ( const std::array<int, 4>& t : split ) mesh.tetrahedra.push_back({corner[t[0]], corner[t[1]], corner[t[2]], corner[t[3]]});
				}
			}
		}
		MeshGeometry::orient(mesh.nodes, mesh.tetrahedra);
		return true;
	}
};

}
