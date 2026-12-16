#pragma once

#include "TetrahedralMesh.h"

namespace perforation {

/**
 * Material - Stiffness and weight, in SI units.
 */
struct Material {
	Real youngsModulus = Real(1e5);
	Real poissonRatio = Real(0.3);
	Real density = Real(1000);
};

/**
 * ElasticElement - What a tetrahedron needs of its rest shape: its volume, and the slope of each corner's shape function.
 */
struct ElasticElement {
	Real volume = Real(0);
	std::array<Vector3r, 4> slopes{};
};

/**
 * ElasticBody - Co-rotational finite elements: each tetrahedron is linear elastic in a frame that follows its own
 * rotation, so large rotations cause no false stress.
 *
 * solve() finds the shape at rest under a load, and step() moves the body on by one implicit (backward Euler) time
 * step. Both repeat a linear solve by conjugate gradients until nothing moves, and never store a matrix.
 */
class ElasticBody final {
public:
	bool create(const VertexArray& rest, const TetrahedronArray& tetrahedra, const IndexArray& fixed, const Material& material) {
		this->rest = rest;
		this->tetrahedra = tetrahedra;
		this->mu = material.youngsModulus / (Real(2) * (Real(1) + material.poissonRatio));
		this->lambda = material.youngsModulus * material.poissonRatio / ((Real(1) + material.poissonRatio) * (Real(1) - Real(2) * material.poissonRatio));
		this->free.assign(rest.size(), false);
		this->masses.assign(rest.size(), Real(0));
		this->elements.clear();
		this->elements.reserve(tetrahedra.size());
		for ( const Tetrahedron& t : tetrahedra ) {
			const Vector3r& a = rest[t[0]];
			const Matrix3r edges{{rest[t[1]] - a, rest[t[2]] - a, rest[t[3]] - a}};
			ElasticElement element;
			element.volume = edges.getDeterminant() / Real(6);
			if ( !(element.volume > Real(0)) ) return false;
			const Matrix3r slopes = edges.getInverse().getTransposed();
			element.slopes = {(slopes.columns[0] + slopes.columns[1] + slopes.columns[2]) * Real(-1), slopes.columns[0], slopes.columns[1], slopes.columns[2]};
			this->elements.push_back(element);
			for ( const Index node : t ) {
				this->free[node] = true;
				this->masses[node] += material.density * element.volume / Real(4);
			}
		}
		for ( const Index node : fixed ) this->free[node] = false;
		return true;
	}

	// The shape at rest under a force on every node. positions is where to start, and then the answer. Fixed nodes stay
	// where they are in it, so moving them first prescribes their displacement.
	bool solve(const VertexArray& forces, VertexArray& positions) const {
		return this->minimize(forces, RealArray(this->rest.size(), Real(0)), positions, positions);
	}

	bool step(const VertexArray& forces, Real seconds, VertexArray& positions, VertexArray& velocities) const {
		const VertexArray before = positions;
		VertexArray coasting = positions;
		RealArray inertia = this->masses;
		for ( std::size_t i = 0; i < positions.size(); i++ ) {
			coasting[i] += velocities[i] * seconds;
			inertia[i] /= seconds * seconds;
		}
		if ( !this->minimize(forces, inertia, coasting, positions) ) return false;
		for ( std::size_t i = 0; i < positions.size(); i++ ) velocities[i] = (positions[i] - before[i]) * (Real(1) / seconds);
		return true;
	}

	// The von Mises stress of every tetrahedron.
	RealArray getStresses(const VertexArray& positions) const {
		RealArray stresses;
		stresses.reserve(this->elements.size());
		for ( std::size_t e = 0; e < this->elements.size(); e++ ) {
			const Matrix3r F = this->getGradient(e, positions);
			const Matrix3r strain = ElasticBody::getStrain(ElasticBody::getRotation(F), F);
			const Matrix3r deviator = strain + Matrix3r::identity() * (-strain.getTrace() / Real(3));
			stresses.push_back(Real(2) * this->mu * std::sqrt(Real(1.5) * ElasticBody::getDot(deviator, deviator)));
		}
		return stresses;
	}

	const RealArray& getMasses() const { return this->masses; }

private:
	using MatrixArray = std::vector<Matrix3r>;

	static Real getDot(const Matrix3r& a, const Matrix3r& b) {
		return a.columns[0].dot(b.columns[0]) + a.columns[1].dot(b.columns[1]) + a.columns[2].dot(b.columns[2]);
	}

	static Real getDot(const VertexArray& a, const VertexArray& b) {
		Real sum = 0;
		for ( std::size_t i = 0; i < a.size(); i++ ) sum += a[i].dot(b[i]);
		return sum;
	}

	static Matrix3r getSymmetric(const Matrix3r& m) { return (m + m.getTransposed()) * Real(0.5); }

	static Matrix3r getStrain(const Matrix3r& R, const Matrix3r& F) { return ElasticBody::getSymmetric(R.getTransposed() * F) + Matrix3r::identity() * Real(-1); }

	// The rotation nearest to F: F's own axes made square, then turned until no torque is left between the two.
	static Matrix3r getRotation(const Matrix3r& F) {
		Vector3r x = F.columns[0], y = F.columns[1];
		x = x.getLength() > Real(1e-12) ? x * (Real(1) / x.getLength()) : Vector3r{Real(1), Real(0), Real(0)};
		y = y - x * x.dot(y);
		if ( y.getLength() < Real(1e-9) ) y = (std::abs(x.x) < Real(0.9) ? Vector3r{Real(1), Real(0), Real(0)} : Vector3r{Real(0), Real(1), Real(0)}).cross(x);
		y = y * (Real(1) / y.getLength());
		Matrix3r R{{x, y, x.cross(y)}};
		for ( int i = 0; i < 100; i++ ) {
			Vector3r torque;
			Real hold = Real(0);
			for ( std::size_t k = 0; k < 3; k++ ) {
				torque += R.columns[k].cross(F.columns[k]);
				hold += R.columns[k].dot(F.columns[k]);
			}
			const Vector3r turn = torque * (Real(1) / (std::abs(hold) + Real(1e-9)));
			const Real angle = turn.getLength();
			if ( angle < Real(1e-13) ) break;
			const Vector3r axis = turn * (Real(1) / angle);
			const Real c = std::cos(angle), s = std::sin(angle);
			for ( Vector3r& column : R.columns ) column = column * c + axis.cross(column) * s + axis * (axis.dot(column) * (Real(1) - c));
		}
		return R;
	}

	// How a tetrahedron stretches and turns values given at the nodes: of positions, its deformation gradient.
	Matrix3r getGradient(std::size_t e, const VertexArray& values) const {
		Matrix3r F{};
		for ( std::size_t a = 0; a < 4; a++ ) {
			const Vector3r& value = values[this->tetrahedra[e][a]];
			const Vector3r& slope = this->elements[e].slopes[a];
			F.columns[0] += value * slope.x;
			F.columns[1] += value * slope.y;
			F.columns[2] += value * slope.z;
		}
		return F;
	}

	Matrix3r getStress(const Matrix3r& strain) const { return strain * (Real(2) * this->mu) + Matrix3r::identity() * (this->lambda * strain.getTrace()); }

	void addForces(std::size_t e, const Matrix3r& stress, VertexArray& forces) const {
		for ( std::size_t a = 0; a < 4; a++ ) forces[this->tetrahedra[e][a]] += stress * this->elements[e].slopes[a] * this->elements[e].volume;
	}

	// The energy to minimize and, when asked for, its gradient and the elements' rotations.
	Real getEnergy(const VertexArray& x, const VertexArray& forces, const RealArray& inertia, const VertexArray& toward, VertexArray* gradient, MatrixArray* rotations) const {
		Real energy = 0;
		for ( std::size_t e = 0; e < this->elements.size(); e++ ) {
			const Matrix3r F = this->getGradient(e, x);
			const Matrix3r R = ElasticBody::getRotation(F);
			const Matrix3r strain = ElasticBody::getStrain(R, F);
			const Matrix3r stress = this->getStress(strain);
			energy += Real(0.5) * this->elements[e].volume * ElasticBody::getDot(stress, strain);
			if ( gradient != nullptr ) this->addForces(e, R * stress, *gradient);
			if ( rotations != nullptr ) (*rotations)[e] = R;
		}
		for ( std::size_t i = 0; i < x.size(); i++ ) {
			const Vector3r away = x[i] - toward[i];
			energy += Real(0.5) * inertia[i] * away.dot(away) - forces[i].dot(x[i] - this->rest[i]);
			if ( gradient != nullptr ) (*gradient)[i] += away * inertia[i] - forces[i];
		}
		return energy;
	}

	// The inverse of each free node's own 3 x 3 block, which guides the conjugate gradients.
	MatrixArray getGuides(const MatrixArray& rotations, const RealArray& inertia) const {
		MatrixArray guides;
		for ( const Real mass : inertia ) guides.push_back(Matrix3r::identity() * mass);
		for ( std::size_t e = 0; e < this->elements.size(); e++ ) {
			for ( std::size_t a = 0; a < 4; a++ ) {
				const Vector3r s = rotations[e] * this->elements[e].slopes[a];
				const Real along = this->elements[e].volume * (this->mu + this->lambda);
				const Real even = this->elements[e].volume * this->mu * s.dot(s);
				Matrix3r& guide = guides[this->tetrahedra[e][a]];
				guide = guide + Matrix3r{{s * (s.x * along), s * (s.y * along), s * (s.z * along)}} + Matrix3r::identity() * even;
			}
		}
		for ( std::size_t i = 0; i < guides.size(); i++ ) guides[i] = this->free[i] ? guides[i].getInverse() : Matrix3r{};
		return guides;
	}

	// Conjugate gradients on the stiffness of the elements in their turned frames.
	VertexArray solveLinear(const MatrixArray& rotations, const RealArray& inertia, const VertexArray& right) const {
		const std::size_t count = this->rest.size();
		const MatrixArray guides = this->getGuides(rotations, inertia);
		VertexArray answer(count), residual = right, guided(count), pushed(count);
		for ( std::size_t i = 0; i < count; i++ ) guided[i] = guides[i] * residual[i];
		VertexArray direction = guided;
		Real match = ElasticBody::getDot(residual, guided);
		const Real enough = match * Real(1e-18);

		for ( int round = 0; round < 20000 && match > enough; round++ ) {
			for ( std::size_t i = 0; i < count; i++ ) pushed[i] = direction[i] * inertia[i];
			for ( std::size_t e = 0; e < this->elements.size(); e++ ) {
				const Matrix3r& R = rotations[e];
				this->addForces(e, R * this->getStress(ElasticBody::getSymmetric(R.getTransposed() * this->getGradient(e, direction))), pushed);
			}
			const Real length = match / ElasticBody::getDot(direction, pushed);
			for ( std::size_t i = 0; i < count; i++ ) {
				if ( !this->free[i] ) continue;
				answer[i] += direction[i] * length;
				residual[i] += pushed[i] * -length;
				guided[i] = guides[i] * residual[i];
			}
			const Real before = match;
			match = ElasticBody::getDot(residual, guided);
			for ( std::size_t i = 0; i < count; i++ ) direction[i] = guided[i] + direction[i] * (match / before);
		}
		return answer;
	}

	bool minimize(const VertexArray& forces, const RealArray& inertia, const VertexArray toward, VertexArray& x) const {
		const std::size_t count = this->rest.size();
		if ( count == 0 || forces.size() != count || x.size() != count ) return false;
		Real size = Real(0);
		for ( const Vector3r& node : this->rest ) size = std::max(size, (node - this->rest[0]).getLength());

		MatrixArray rotations(this->elements.size());
		for ( int turn = 0; turn < 200; turn++ ) {
			VertexArray down(count), trial(count);
			const Real energy = this->getEnergy(x, forces, inertia, toward, &down, &rotations);
			for ( std::size_t i = 0; i < count; i++ ) down[i] = this->free[i] ? down[i] * Real(-1) : Vector3r{};
			const VertexArray change = this->solveLinear(rotations, inertia, down);

			Real largest = Real(0);
			for ( const Vector3r& c : change ) largest = std::max(largest, c.getLength());
			const bool settled = largest < Real(1e-9) * size;

			// Shortened until it lowers the energy enough.
			const Real slope = ElasticBody::getDot(change, down);
			for ( Real length = Real(1); length > Real(1e-10); length *= Real(0.5) ) {
				for ( std::size_t i = 0; i < count; i++ ) trial[i] = x[i] + change[i] * length;
				if ( settled || this->getEnergy(trial, forces, inertia, toward, nullptr, nullptr) <= energy - Real(1e-4) * length * slope + Real(1e-13) * std::abs(energy) ) break;
			}
			x = trial;
			if ( settled ) return true;
		}
		return false;
	}

	VertexArray rest;
	TetrahedronArray tetrahedra;
	std::vector<ElasticElement> elements;
	std::vector<bool> free;
	RealArray masses;
	Real mu = Real(0);
	Real lambda = Real(0);
};

}
