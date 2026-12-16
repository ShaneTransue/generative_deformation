#pragma once

#include "TetrahedralMesh.h"

namespace perforation {

/**
 * PerforatedMesh - The material left around the windows, as smaller tetrahedra.
 */
struct PerforatedMesh {
	VertexArray nodes;				// the input nodes first, in order
	TetrahedronArray pieces;		// for simulation
	TriangleArray surface;			// for printing: closed, facing out
	IndexArray parents;				// the input tetrahedron each piece came from
};

/**
 * FaceWindow - A face of the input mesh: its corners in ascending order, the tetrahedra on both sides (the same one
 * twice on the outside), and the nodes of its window, one next to each corner.
 */
struct FaceWindow {
	Triangle corners{};
	Index first = 0;
	Index last = 0;
	bool open = false;
	Triangle nodes{};
};

/**
 * Perforator - Opens a triangular window in every face of a tetrahedral mesh.
 *
 * A window is its face, inset towards the incenter by a fraction from 0 to 1. Near 0 leaves thin struts and 1 closes
 * the face. The material around the windows of a tetrahedron is always the same 22 pieces:
 *
 * - corner: 4 of them, 1 piece each, a node and the 3 window corners next to it;
 * - edge: 6 of them, 3 pieces each, the wedge between two windows.
 *
 * A solid tetrahedron (inset 1) is a fan of pieces from its center. Where two tetrahedra with different insets meet,
 * their shared window takes the mean, so neighboring pieces always share whole faces.
 */
class Perforator final {
public:
	// insets: one per tetrahedron, above 0. Tetrahedra smaller than minimumVolume stay solid.
	static bool perforate(const TetrahedralMesh& input, const RealArray& insets, PerforatedMesh& result, Real minimumVolume = Real(0)) {
		const std::size_t count = input.tetrahedra.size();
		if ( count == 0 || insets.size() != count ) return false;
		for ( const Real inset : insets ) {
			if ( !(inset > Real(0)) ) return false;
		}

		TetrahedronArray tetrahedra = input.tetrahedra;
		MeshGeometry::orient(input.nodes, tetrahedra);
		WindowArray windows;
		TetrahedronArray windowsOf(count);
		if ( !Perforator::findWindows(tetrahedra, windows, windowsOf) ) return false;

		std::vector<bool> solid(count);
		for ( std::size_t t = 0; t < count; t++ ) {
			solid[t] = insets[t] >= Real(1) - Real(1e-6) || MeshGeometry::getVolume(input.nodes, tetrahedra[t]) < minimumVolume;
		}

		result = PerforatedMesh();
		result.nodes = input.nodes;
		Perforator::placeWindows(insets, solid, windows, result.nodes);
		for ( Index t = 0; t < count; t++ ) {
			if ( solid[t] ) Perforator::addSolid(tetrahedra[t], windowsOf[t], windows, t, result);
			else Perforator::addOpen(tetrahedra[t], windowsOf[t], windows, t, result);
		}
		MeshGeometry::orient(result.nodes, result.pieces);
		result.surface = MeshGeometry::getSurface(result.pieces);
		return true;
	}

private:
	using WindowArray = std::vector<FaceWindow>;

	// Every distinct face once, and the four faces of each tetrahedron.
	static bool findWindows(const TetrahedronArray& tetrahedra, WindowArray& windows, TetrahedronArray& windowsOf) {
		std::vector<std::pair<Triangle, Index>> sides;		// sorted corners, and tetrahedron x 4 + face
		for ( Index t = 0; t < tetrahedra.size(); t++ ) {
			for ( Index f = 0; f < 4; f++ ) {
				const std::array<int, 3>& face = MeshGeometry::faces[f];
				Triangle key{tetrahedra[t][face[0]], tetrahedra[t][face[1]], tetrahedra[t][face[2]]};
				std::sort(key.begin(), key.end());
				sides.emplace_back(key, t * 4 + f);
			}
		}
		std::sort(sides.begin(), sides.end());

		for ( std::size_t i = 0; i < sides.size(); ) {
			FaceWindow window;
			window.corners = sides[i].first;
			window.first = sides[i].second / 4;
			std::size_t next = i;
			for ( ; next < sides.size() && sides[next].first == sides[i].first; next++ ) {
				window.last = sides[next].second / 4;
				windowsOf[window.last][sides[next].second % 4] = static_cast<Index>(windows.size());
			}
			if ( next - i > 2 ) return false;		// more than two tetrahedra at a face
			windows.push_back(window);
			i = next;
		}
		return true;
	}

	static void placeWindows(const RealArray& insets, const std::vector<bool>& solid, WindowArray& windows, VertexArray& nodes) {
		for ( FaceWindow& window : windows ) {
			window.open = !(solid[window.first] && solid[window.last]);
			if ( !window.open ) continue;

			// Where one side is solid, the other decides.
			const Real one = insets[solid[window.first] ? window.last : window.first];
			const Real two = insets[solid[window.last] ? window.first : window.last];
			const Real inset = (one + two) / Real(2);

			const Vector3r a = nodes[window.corners[0]], b = nodes[window.corners[1]], c = nodes[window.corners[2]];
			const Real la = (b - c).getLength(), lb = (c - a).getLength(), lc = (a - b).getLength();
			const Vector3r incenter = (a * la + b * lb + c * lc) * (Real(1) / (la + lb + lc));
			for ( std::size_t k = 0; k < 3; k++ ) {
				const Vector3r corner = nodes[window.corners[k]];
				window.nodes[k] = static_cast<Index>(nodes.size());
				nodes.push_back(corner + (incenter - corner) * inset);
			}
		}
	}

	// The window's node next to one of its corners.
	static Index getNodeBeside(const FaceWindow& window, Index corner) {
		return window.nodes[corner == window.corners[0] ? 0 : (corner == window.corners[1] ? 1 : 2)];
	}

	static void add(Index a, Index b, Index c, Index d, Index parent, PerforatedMesh& result) {
		result.pieces.push_back({a, b, c, d});
		result.parents.push_back(parent);
	}

	static void addOpen(const Tetrahedron& t, const Tetrahedron& own, const WindowArray& windows, Index parent, PerforatedMesh& result) {
		for ( std::size_t v = 0; v < 4; v++ ) {
			const FaceWindow& f = windows[own[(v + 1) % 4]];
			const FaceWindow& g = windows[own[(v + 2) % 4]];
			const FaceWindow& h = windows[own[(v + 3) % 4]];
			Perforator::add(t[v], Perforator::getNodeBeside(f, t[v]), Perforator::getNodeBeside(g, t[v]), Perforator::getNodeBeside(h, t[v]), parent, result);
		}

		// Each edge's two corners, and the two faces that meet in it.
		static constexpr std::array<std::array<int, 4>, 6> edges{{{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}, {1, 2, 0, 3}, {1, 3, 0, 2}, {2, 3, 0, 1}}};
		for ( const std::array<int, 4>& edge : edges ) {
			// From the lower numbered node, so that both sides of a face split it along the same diagonal.
			const Index a = std::min(t[edge[0]], t[edge[1]]), b = std::max(t[edge[0]], t[edge[1]]);
			const FaceWindow& f = windows[own[edge[2]]];
			const FaceWindow& g = windows[own[edge[3]]];
			const Index fa = Perforator::getNodeBeside(f, a), fb = Perforator::getNodeBeside(f, b);
			const Index ga = Perforator::getNodeBeside(g, a), gb = Perforator::getNodeBeside(g, b);
			Perforator::add(a, b, fb, gb, parent, result);
			Perforator::add(a, fa, fb, gb, parent, result);
			Perforator::add(a, fa, gb, ga, parent, result);
		}
	}

	static void addSolid(const Tetrahedron& t, const Tetrahedron& own, const WindowArray& windows, Index parent, PerforatedMesh& result) {
		const Index center = static_cast<Index>(result.nodes.size());
		result.nodes.push_back((result.nodes[t[0]] + result.nodes[t[1]] + result.nodes[t[2]] + result.nodes[t[3]]) * Real(0.25));
		static constexpr std::array<std::array<int, 2>, 3> sides{{{0, 1}, {0, 2}, {1, 2}}};
		for ( const Index w : own ) {
			const FaceWindow& window = windows[w];
			if ( !window.open ) {
				Perforator::add(center, window.corners[0], window.corners[1], window.corners[2], parent, result);
				continue;
			}
			Perforator::add(center, window.nodes[0], window.nodes[1], window.nodes[2], parent, result);
			for ( const std::array<int, 2>& side : sides ) {
				const Index a = window.corners[side[0]], b = window.corners[side[1]];
				Perforator::add(center, a, b, window.nodes[side[1]], parent, result);
				Perforator::add(center, a, window.nodes[side[0]], window.nodes[side[1]], parent, result);
			}
		}
	}
};

}
