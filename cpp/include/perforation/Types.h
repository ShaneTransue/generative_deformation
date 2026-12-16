#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace perforation {

using Real = double;
using Index = std::uint32_t;

/**
 * Vector3 - A position or direction in space.
 */
template <typename T>
struct Vector3 {
	T x = T(0);
	T y = T(0);
	T z = T(0);

	Vector3 operator+(const Vector3& other) const { return {this->x + other.x, this->y + other.y, this->z + other.z}; }
	Vector3 operator-(const Vector3& other) const { return {this->x - other.x, this->y - other.y, this->z - other.z}; }
	Vector3 operator*(T scale) const { return {this->x * scale, this->y * scale, this->z * scale}; }
	Vector3& operator+=(const Vector3& other) { return *this = *this + other; }

	T dot(const Vector3& other) const { return this->x * other.x + this->y * other.y + this->z * other.z; }
	T getLength() const { return std::sqrt(this->dot(*this)); }

	Vector3 cross(const Vector3& other) const {
		return {this->y * other.z - this->z * other.y, this->z * other.x - this->x * other.z, this->x * other.y - this->y * other.x};
	}
};

/**
 * Matrix3 - A 3 x 3 matrix, kept as its three columns.
 */
template <typename T>
struct Matrix3 {
	std::array<Vector3<T>, 3> columns;

	static Matrix3 identity() { return {{Vector3<T>{T(1), T(0), T(0)}, Vector3<T>{T(0), T(1), T(0)}, Vector3<T>{T(0), T(0), T(1)}}}; }

	Vector3<T> operator*(const Vector3<T>& v) const { return this->columns[0] * v.x + this->columns[1] * v.y + this->columns[2] * v.z; }
	Matrix3 operator*(const Matrix3& other) const { return {{*this * other.columns[0], *this * other.columns[1], *this * other.columns[2]}}; }
	Matrix3 operator*(T scale) const { return {{this->columns[0] * scale, this->columns[1] * scale, this->columns[2] * scale}}; }

	Matrix3 operator+(const Matrix3& other) const {
		return {{this->columns[0] + other.columns[0], this->columns[1] + other.columns[1], this->columns[2] + other.columns[2]}};
	}

	Matrix3 getTransposed() const {
		const auto& c = this->columns;
		return {{Vector3<T>{c[0].x, c[1].x, c[2].x}, Vector3<T>{c[0].y, c[1].y, c[2].y}, Vector3<T>{c[0].z, c[1].z, c[2].z}}};
	}

	T getDeterminant() const { return this->columns[0].dot(this->columns[1].cross(this->columns[2])); }
	T getTrace() const { return this->columns[0].x + this->columns[1].y + this->columns[2].z; }

	Matrix3 getInverse() const {
		const auto& c = this->columns;
		const Matrix3 rows{{c[1].cross(c[2]), c[2].cross(c[0]), c[0].cross(c[1])}};
		return rows.getTransposed() * (T(1) / this->getDeterminant());
	}
};

using Vector3r = Vector3<Real>;
using Matrix3r = Matrix3<Real>;
using Triangle = std::array<Index, 3>;
using Tetrahedron = std::array<Index, 4>;

using VertexArray = std::vector<Vector3r>;
using TriangleArray = std::vector<Triangle>;
using TetrahedronArray = std::vector<Tetrahedron>;
using IndexArray = std::vector<Index>;
using RealArray = std::vector<Real>;

}
