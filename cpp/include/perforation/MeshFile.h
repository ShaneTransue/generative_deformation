#pragma once

#include "TetrahedralMesh.h"

#include <fstream>
#include <string>

namespace perforation {

/**
 * MeshFile - Reads .node and .ele pairs, and writes surfaces as .obj for printing.
 */
class MeshFile final {
public:
	// stem: the path without .node or .ele.
	static bool read(const std::string& stem, TetrahedralMesh& mesh) {
		std::ifstream nodeFile(stem + ".node"), elementFile(stem + ".ele");
		std::size_t count = 0, number = 0, first = 0;
		std::string rest;
		if ( !(nodeFile >> count) || !std::getline(nodeFile, rest) ) return false;
		mesh.nodes.resize(count);
		for ( std::size_t i = 0; i < count; i++ ) {
			Vector3r& node = mesh.nodes[i];
			if ( !(nodeFile >> number >> node.x >> node.y >> node.z) ) return false;
			std::getline(nodeFile, rest);
			if ( i == 0 ) first = number;
		}

		if ( !(elementFile >> count) || !std::getline(elementFile, rest) ) return false;
		mesh.tetrahedra.resize(count);
		for ( Tetrahedron& t : mesh.tetrahedra ) {
			if ( !(elementFile >> number >> t[0] >> t[1] >> t[2] >> t[3]) ) return false;
			std::getline(elementFile, rest);
			for ( Index& node : t ) {
				node -= static_cast<Index>(first);
				if ( node >= mesh.nodes.size() ) return false;
			}
		}
		MeshGeometry::orient(mesh.nodes, mesh.tetrahedra);
		return true;
	}

	static bool writeObj(const std::string& path, const VertexArray& nodes, const TriangleArray& triangles) {
		std::ofstream file(path);
		file.precision(9);
		for ( const Vector3r& n : nodes ) file << "v " << n.x << ' ' << n.y << ' ' << n.z << '\n';
		for ( const Triangle& t : triangles ) file << "f " << t[0] + 1 << ' ' << t[1] + 1 << ' ' << t[2] + 1 << '\n';
		return file.good();
	}
};

}
