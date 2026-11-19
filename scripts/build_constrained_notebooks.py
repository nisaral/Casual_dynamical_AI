"""Build Module 04: equality constraints, duality, KKT, and linear SVMs."""
from math_notebook_builder import LINEAR_SOLVE, write_notebook

MODULE = "04_constrained_optimization"

EQUALITY_QP = """
def equality_quadratic(curvature, linear, constraints, targets):
    variable_count = curvature.shape[0]
    constraint_count = constraints.shape[0]
    bordered_system = np.block([[curvature, constraints.T],
                                [constraints, np.zeros((constraint_count, constraint_count))]])
    solution = solve_linear_system(bordered_system, np.concatenate([-linear, targets]))
    return solution[:variable_count], solution[variable_count:]
"""

DUAL_ASCENT = """
def quadratic_dual_value(curvature, linear, constraints, bounds, multipliers):
    if np.any(multipliers < 0):
        raise ValueError("Inequality dual multipliers must be nonnegative.")
    shifted_linear = linear + constraints.T @ multipliers
    return -0.5 * shifted_linear @ solve_linear_system(curvature, shifted_linear) - multipliers @ bounds

def projected_dual_ascent(curvature, linear, constraints, bounds, step_size=0.2, tolerance=1e-10, max_iterations=20000):
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("Use a positive finite step size.")
    unconstrained = -solve_linear_system(curvature, linear)
    inverse_constraints = solve_linear_system(curvature, constraints.T)
    multipliers = np.zeros(constraints.shape[0])
    dual_history = [quadratic_dual_value(curvature, linear, constraints, bounds, multipliers)]
    for iteration in range(max_iterations):
        primal = unconstrained - inverse_constraints @ multipliers
        next_multipliers = np.maximum(0, multipliers + step_size * (constraints @ primal - bounds))
        change = np.linalg.norm(next_multipliers - multipliers)
        multipliers = next_multipliers
        dual_history.append(quadratic_dual_value(curvature, linear, constraints, bounds, multipliers))
        if change <= tolerance:
            break
    primal = unconstrained - inverse_constraints @ multipliers
    return primal, multipliers, np.array(dual_history)
"""


def build_lagrange_multipliers():
    write_notebook(
        MODULE, "lagrange_multipliers.ipynb", "Module 04 — Lagrange Multipliers and Equality Geometry",
        theory=r"""
        At a regular constrained optimum of $f(x)$ subject to $h(x)=0$, every tangent
        direction $p$ satisfying $Dh(x)p=0$ has $\nabla f(x)^Tp=0$. Thus the objective
        gradient lies in the row space of the constraint Jacobian:
        $\nabla f+Dh^T\nu=0$. This produces the Lagrangian
        $\mathcal L(x,\nu)=f(x)+\nu^Th(x)$. Constraint independence is a qualification,
        not something that can be ignored when gradients vanish or constraints repeat.

        For $f=\tfrac12x^THx+q^Tx$, $H\succ0$, and independent affine equalities
        $Ax=b$, stationarity and feasibility combine into
        $[H\ A^T; A\ 0][x;\nu]=[-q;b]$.
        This indefinite bordered system is nonsingular under those assumptions.
        For a feasible perturbation $p$ with $Ap=0$, the objective difference from a
        stationary point is $\tfrac12p^THp>0$, proving unique global optimality.

        With our sign convention $\mathcal L=f+\nu^T(Ax-b)$, the optimal value's
        sensitivity to the equality target is $\partial f_*/\partial b=-\nu$.
        We check the sign by perturbing the target. For nonlinear constraints,
        Lagrange stationarity alone is not sufficient to certify a minimum.
        """,
        implementation=LINEAR_SOLVE + EQUALITY_QP,
        verification="""
curvature = np.diag([2., 1.])
desired_point = np.array([2., -1.])
linear = -curvature @ desired_point
constraints = np.array([[1., 1.]])
targets = np.array([0.5])
solution, multipliers = equality_quadratic(curvature, linear, constraints, targets)
objective = lambda point: 0.5 * point @ curvature @ point + linear @ point
gradient = lambda point: curvature @ point + linear
reference = optimize.minimize(objective, np.zeros(2), jac=gradient, method="SLSQP",
                              constraints=[optimize.LinearConstraint(constraints, targets, targets)],
                              options={"ftol": 1e-12, "maxiter": 200})
assert reference.success, reference.message
np.testing.assert_allclose(solution, reference.x, atol=1e-7)
np.testing.assert_allclose(constraints @ solution, targets, atol=1e-12)
np.testing.assert_allclose(gradient(solution) + constraints.T @ multipliers, 0, atol=1e-12)
perturbation = 1e-6
perturbed_solution, perturbed_multipliers = equality_quadratic(curvature, linear, constraints, targets + perturbation)
value_derivative = (objective(perturbed_solution) - objective(solution)) / perturbation
np.testing.assert_allclose(value_derivative, -multipliers[0], atol=1e-5)
random_factor = rng.normal(size=(4, 4))
random_curvature = random_factor.T @ random_factor + np.eye(4)
random_constraints = rng.normal(size=(2, 4))
random_linear, random_targets = rng.normal(size=4), rng.normal(size=2)
random_solution, random_multipliers = equality_quadratic(random_curvature, random_linear, random_constraints, random_targets)
np.testing.assert_allclose(random_constraints @ random_solution, random_targets, atol=1e-10)
np.testing.assert_allclose(random_curvature @ random_solution + random_linear + random_constraints.T @ random_multipliers, 0, atol=1e-10)
print("Constrained optimum:", solution, "Multiplier:", multipliers)
print("Bordered-system identities, shadow-price sign, and SciPy SLSQP reference pass.")
""",
        visualization="""
horizontal, vertical = np.meshgrid(np.linspace(-1, 3, 160), np.linspace(-3, 2, 160))
surface = (horizontal - desired_point[0]) ** 2 + 0.5 * (vertical - desired_point[1]) ** 2
figure, axis = plt.subplots(figsize=(7, 5))
axis.contour(horizontal, vertical, surface, levels=18)
line_coordinates = np.linspace(-1, 3, 200)
axis.plot(line_coordinates, targets[0] - line_coordinates, color="crimson", label="equality constraint")
axis.scatter(*desired_point, marker="x", s=80, label="unconstrained optimum")
axis.scatter(*solution, s=70, label="constrained optimum")
objective_gradient = gradient(solution)
axis.quiver(*solution, *objective_gradient, color="green", angles="xy", scale_units="xy", scale=1)
axis.set(xlabel="parameter 1", ylabel="parameter 2", title="Gradient normal to the feasible tangent", ylim=(-3, 2))
axis.legend()
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        Allocate reversible thruster commands to achieve a desired planar force with
        minimum weighted effort. The force map is an equality constraint, while the
        curvature weights actuator cost. This assumes an exact linear map and permits
        signed commands. Real saturation / nonnegative thrust requires inequalities.
        """,
        application="""
force_map = np.array([[1., 0., 1., 0.], [0., 1., 0., 1.]])
desired_force = np.array([2., -1.])
actuator_cost = np.diag([1., 1., 2., 3.])
thruster_commands, force_prices = equality_quadratic(actuator_cost, np.zeros(4), force_map, desired_force)
np.testing.assert_allclose(force_map @ thruster_commands, desired_force, atol=1e-12)
print("Minimum-effort thruster commands:", thruster_commands, "Force:", force_map @ thruster_commands)
""",
        exercises=r"""
        1. Recover the ordinary orthogonal projection when $H=I$.
        2. Add a duplicate equality and explain the bordered matrix's singularity.
        3. Derive the second-order tangent-space condition for a nonlinear equality.

        References: Boyd and Vandenberghe, *Convex Optimization*, equality-constrained QPs;
        Nocedal and Wright, *Numerical Optimization*, constrained optimality conditions.
        """,
    )


def build_duality():
    write_notebook(
        MODULE, "duality.ipynb", "Module 04 — Lagrangian Duality, Bounds, and Shadow Prices",
        theory=r"""
        For $\min f(x)$ subject to $Ax\le b$, the Lagrangian is
        $\mathcal L=f(x)+\lambda^T(Ax-b)$ with $\lambda\ge0$.
        On a feasible point, $\mathcal L\le f$; taking the infimum over all $x$ gives
        $g(\lambda)\le f_*$. This **weak duality** needs no convexity. The dual function
        is concave because it is a pointwise infimum of affine functions of $\lambda$.

        For $f=\tfrac12x^THx+q^Tx$, $H\succ0$, minimizing the Lagrangian gives
        $x(\lambda)=-H^{-1}(q+A^T\lambda)$ and
        $g(\lambda)=-\tfrac12(q+A^T\lambda)^TH^{-1}(q+A^T\lambda)-\lambda^Tb$.
        Its gradient is $Ax(\lambda)-b$. Projected gradient ascent maintains dual
        feasibility; use a step below $2/\lambda_{\max}(AH^{-1}A^T)$ for this smooth
        concave quadratic. We provide a conservative step for the examples.

        For convex differentiable $f$ and affine constraints, strict feasibility
        (Slater's condition) ensures strong duality and existence of suitable KKT
        multipliers under standard finite-optimum assumptions. Slater is sufficient,
        not necessary. Nonconvex problems may have a duality gap.

        A *feasible* primal objective is an upper bound; a dual-feasible value is a
        lower bound. Early $x(\lambda)$ iterates can be infeasible, so their objective
        is **not** automatically an upper bound. Under regularity the inequality
        bound's marginal value is $\partial f_*/\partial b_i=-\lambda_i$.
        """,
        implementation=LINEAR_SOLVE + DUAL_ASCENT,
        verification="""
curvature = np.eye(2)
linear = np.array([-2., -2.])
constraints = np.array([[1., 1.], [-1., 0.], [0., -1.]])
bounds = np.array([1., 0., 0.])
objective = lambda point: 0.5 * point @ curvature @ point + linear @ point
gradient = lambda point: curvature @ point + linear
strictly_feasible = np.array([0.25, 0.25])
assert np.all(constraints @ strictly_feasible < bounds)
solution, multipliers, dual_history = projected_dual_ascent(curvature, linear, constraints, bounds, step_size=0.25)
reference = optimize.minimize(objective, strictly_feasible, jac=gradient, method="SLSQP",
                              constraints=[optimize.LinearConstraint(constraints, -np.inf, bounds)],
                              options={"ftol": 1e-12})
assert reference.success, reference.message
np.testing.assert_allclose(solution, reference.x, atol=1e-8)
assert np.max(constraints @ solution - bounds) < 1e-8
assert np.min(multipliers) >= 0
np.testing.assert_allclose(multipliers * (constraints @ solution - bounds), 0, atol=1e-8)
gap = objective(solution) - quadratic_dual_value(curvature, linear, constraints, bounds, multipliers)
assert abs(gap) < 1e-8
for trial in range(20):
    trial_multipliers = rng.uniform(0, 5, size=3)
    assert quadratic_dual_value(curvature, linear, constraints, bounds, trial_multipliers) <= objective(reference.x) + 1e-10
print("Primal optimum:", solution, "Dual multipliers:", multipliers, "Duality gap:", gap)
print("Weak-duality bounds, Slater point, complementary slackness, and SciPy reference pass.")
""",
        visualization="""
figure, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].fill([0, 1, 0], [0, 0, 1], alpha=0.25, label="feasible triangle")
axes[0].scatter(*solution, color="crimson", label="primal optimum")
axes[0].scatter(2, 2, marker="x", label="unconstrained optimum")
axes[0].set(xlabel="allocation 1", ylabel="allocation 2", title="Feasibility versus preference", aspect="equal")
axes[0].legend()
axes[1].plot(dual_history, label="dual lower bound")
axes[1].axhline(objective(reference.x), color="crimson", linestyle="--", label="feasible optimal value")
axes[1].set(xlabel="iteration", ylabel="objective value", title="Closing the primal–dual gap")
axes[1].legend()
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        A shared current / effort budget couples otherwise independent actuators.
        The budget's dual multiplier measures how much the optimum improves when the
        budget is relaxed. This is a planning resource price, not an authorization to
        increase a physical motor's electrical or thermal limits.
        """,
        application="""
actuator_curvature = np.diag([1., 2., 4.])
actuator_preference = -np.ones(3)
budget_constraints = np.vstack([np.ones((1, 3)), -np.eye(3)])
budget_bounds = np.array([0.8, 0., 0., 0.])
allocation, budget_multipliers, budget_history = projected_dual_ascent(actuator_curvature, actuator_preference,
                                                                    budget_constraints, budget_bounds, step_size=0.1)
assert np.max(budget_constraints @ allocation - budget_bounds) < 1e-8
print("Allocated commands:", allocation, "Total:", allocation.sum())
print("Shared-budget marginal value:", budget_multipliers[0])
""",
        exercises=r"""
        1. Derive the dual Hessian and a valid step size from its largest eigenvalue.
        2. Perturb the shared budget and numerically check the multiplier's sensitivity sign.
        3. Give an infeasible primal point whose objective lies below the optimum; explain why it is not an upper bound.

        References: Boyd and Vandenberghe, *Convex Optimization*, duality and sensitivity analysis.
        """,
    )


ACTIVE_SET_QP = """
from itertools import combinations

def active_set_quadratic(curvature, linear, constraints, bounds, tolerance=1e-9):
    variable_count = curvature.shape[0]
    constraint_count = constraints.shape[0]
    if constraint_count > 12:
        raise ValueError("Exact active-set enumeration is restricted to small teaching problems.")
    best_value = np.inf
    best_result = None
    for active_count in range(min(variable_count, constraint_count) + 1):
        for active_indices in combinations(range(constraint_count), active_count):
            indices = np.array(active_indices, dtype=int)
            try:
                point, active_multipliers = equality_quadratic(curvature, linear, constraints[indices], bounds[indices])
            except np.linalg.LinAlgError:
                continue
            if np.any(constraints @ point - bounds > tolerance) or np.any(active_multipliers < -tolerance):
                continue
            value = 0.5 * point @ curvature @ point + linear @ point
            if value < best_value:
                multipliers = np.zeros(constraint_count)
                multipliers[indices] = np.maximum(active_multipliers, 0)
                best_value = value
                best_result = point, multipliers, active_indices
    if best_result is None:
        raise ValueError("No feasible nonsingular active set found.")
    return best_result

def kkt_residuals(curvature, linear, constraints, bounds, point, multipliers):
    violations = constraints @ point - bounds
    return {"stationarity": np.linalg.norm(curvature @ point + linear + constraints.T @ multipliers),
            "primal_feasibility": max(0., np.max(violations, initial=0.)),
            "dual_feasibility": max(0., -np.min(multipliers, initial=0.)),
            "complementarity": np.max(np.abs(multipliers * violations), initial=0.)}
"""


def build_kkt():
    write_notebook(
        MODULE, "kkt.ipynb", "Module 04 — KKT Conditions and Active-Set Quadratic Programming",
        theory=r"""
        For differentiable $f$, inequalities $g_i\le0$, and equalities $h=0$, KKT is:
        **stationarity** $\nabla f+\sum_i\lambda_i\nabla g_i+Dh^T\nu=0$;
        **primal feasibility** $g_i\le0$, $h=0$;
        **dual feasibility** $\lambda_i\ge0$;
        **complementarity** $\lambda_i g_i=0$.
        A constraint can be binding with zero multiplier; binding does not imply a
        strictly positive shadow price. Multipliers for inactive inequalities vanish.

        Under a constraint qualification these conditions are necessary at a local
        optimum. With convex $f$, convex inequalities, and affine equalities they are
        sufficient for global optimality: convexity bounds $f(z)-f(x)$ below by
        $\nabla f(x)^T(z-x)$, and stationarity / feasible constraints make this lower
        bound nonnegative. Strictly convex $f$ additionally gives a unique primal optimum.

        For a small SPD quadratic with affine inequalities, enumerate candidate active
        sets, solve each equality-constrained bordered system, and keep only primal /
        dual-feasible candidates. A linearly independent active subset has at most
        the number of variables; singular redundant subsets are skipped. This exact
        enumeration is exponential, not a scalable production QP solver.

        Check all four residuals. A small objective value without feasibility is not
        a constrained solution, and stationarity without multiplier signs can certify
        the wrong boundary point. We also test inactive, redundant, and infeasible cases.
        """,
        implementation=LINEAR_SOLVE + EQUALITY_QP + ACTIVE_SET_QP,
        verification="""
curvature = np.diag([1., 2.])
preferred_point = np.array([2., -1.])
linear = -curvature @ preferred_point
constraints = np.array([[1., 1.], [-1., 0.], [0., -1.]])
bounds = np.array([1., 0., 0.])
solution, multipliers, active_indices = active_set_quadratic(curvature, linear, constraints, bounds)
objective = lambda point: 0.5 * point @ curvature @ point + linear @ point
reference = optimize.minimize(objective, [0.2, 0.2], jac=lambda point: curvature @ point + linear,
                              method="SLSQP", constraints=[optimize.LinearConstraint(constraints, -np.inf, bounds)],
                              options={"ftol": 1e-12})
assert reference.success, reference.message
np.testing.assert_allclose(solution, reference.x, atol=1e-7)
residuals = kkt_residuals(curvature, linear, constraints, bounds, solution, multipliers)
assert max(residuals.values()) < 1e-8
inactive_linear = -curvature @ np.array([0.2, 0.2])
inactive_solution, inactive_multipliers, inactive_set = active_set_quadratic(curvature, inactive_linear, constraints, bounds)
assert not inactive_set
np.testing.assert_allclose(inactive_multipliers, 0)
redundant_constraints = np.vstack([constraints, constraints[0]])
redundant_bounds = np.append(bounds, bounds[0])
redundant_solution, redundant_multipliers, redundant_set = active_set_quadratic(curvature, linear, redundant_constraints, redundant_bounds)
np.testing.assert_allclose(redundant_solution, solution, atol=1e-10)
try:
    active_set_quadratic(np.eye(1), np.zeros(1), np.array([[1.], [-1.]]), np.array([0., -1.]))
except ValueError:
    print("Infeasible QP correctly rejected.")
else:
    raise AssertionError("An infeasible QP must not produce a solution.")
print("Optimum:", solution, "Active set:", active_indices, "Multipliers:", multipliers)
print("All four KKT residuals:", residuals)
""",
        visualization="""
horizontal, vertical = np.meshgrid(np.linspace(-0.5, 2.5, 160), np.linspace(-1.5, 1.5, 160))
surface = 0.5 * (horizontal - preferred_point[0]) ** 2 + (vertical - preferred_point[1]) ** 2
figure, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].contour(horizontal, vertical, surface, levels=18)
axes[0].fill([0, 1, 0], [0, 0, 1], alpha=0.25)
axes[0].scatter(*solution, color="crimson", label="KKT optimum")
axes[0].scatter(*preferred_point, marker="x", label="unconstrained preference")
axes[0].set(xlabel="parameter 1", ylabel="parameter 2", title="Two active boundary constraints")
axes[0].legend()
axes[1].bar(np.arange(len(multipliers)), multipliers)
axes[1].set(xlabel="inequality index", ylabel="multiplier", title="Only active constraints carry prices")
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        Project an unconstrained controller's proposed command onto simple box and
        aggregate bounds by minimizing $\tfrac12\|u-u_{desired}\|^2$. The QP returns
        the smallest modification satisfying the stated inequalities. These numeric
        command bounds are **not** collision avoidance, a control-barrier certificate,
        or evidence of robustness to model error on hardware.
        """,
        application="""
desired_command = np.array([1.2, 0.4, 0.4])
command_constraints = np.vstack([np.eye(3), -np.eye(3), np.ones((1, 3))])
command_bounds = np.concatenate([np.full(6, 0.5), [0.6]])
filtered_command, command_multipliers, command_active_set = active_set_quadratic(np.eye(3), -desired_command,
                                                                             command_constraints, command_bounds)
assert np.max(command_constraints @ filtered_command - command_bounds) < 1e-10
assert max(kkt_residuals(np.eye(3), -desired_command, command_constraints, command_bounds,
                         filtered_command, command_multipliers).values()) < 1e-8
print("Proposed command:", desired_command, "Constrained command:", filtered_command)
""",
        exercises=r"""
        1. Construct a binding inequality with zero multiplier and explain its degeneracy.
        2. Reverse one multiplier sign and observe which KKT checks fail.
        3. Replace enumeration with an iterative active-set or interior-point method for a larger QP.

        References: Boyd and Vandenberghe, *Convex Optimization*, KKT conditions;
        Nocedal and Wright, *Numerical Optimization*, active-set methods.
        """,
    )


SMO = """
def linear_svm_smo(features, labels, penalty=1., tolerance=1e-5, max_sweeps=3000):
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels, dtype=float)
    if features.ndim != 2 or labels.shape != (features.shape[0],) or not np.array_equal(np.unique(labels), [-1., 1.]):
        raise ValueError("Use a feature matrix and both classes labeled -1 / +1.")
    if not np.isfinite(features).all():
        raise ValueError("Features must be finite.")
    if penalty is not None and (not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Soft-margin penalty must be positive and finite.")
    upper_limit = np.inf if penalty is None else float(penalty)
    gram = features @ features.T
    alphas = np.zeros(features.shape[0])
    bias = 0.
    def dual_objective(candidate_alphas):
        signed = candidate_alphas * labels
        return candidate_alphas.sum() - 0.5 * signed @ gram @ signed
    for sweep in range(max_sweeps):
        for first_index in range(features.shape[0]):
            scores = gram @ (alphas * labels) + bias
            errors = scores - labels
            signed_error = labels[first_index] * errors[first_index]
            if not ((signed_error < -tolerance and alphas[first_index] < upper_limit - 1e-12) or
                    (signed_error > tolerance and alphas[first_index] > 1e-12)):
                continue
            second_candidates = np.argsort(-np.abs(errors[first_index] - errors))
            for second_index in second_candidates:
                if first_index == second_index:
                    continue
                old_first, old_second = alphas[first_index], alphas[second_index]
                label_product = labels[first_index] * labels[second_index]
                if label_product < 0:
                    lower = max(0., old_second - old_first)
                    upper = min(upper_limit, upper_limit + old_second - old_first)
                else:
                    lower = max(0., old_first + old_second - upper_limit)
                    upper = min(upper_limit, old_first + old_second)
                if upper - lower <= 1e-12:
                    continue
                curvature = gram[first_index, first_index] + gram[second_index, second_index] - 2 * gram[first_index, second_index]
                if curvature > 1e-12:
                    new_second = np.clip(old_second + labels[second_index] * (errors[first_index] - errors[second_index]) / curvature, lower, upper)
                else:
                    if not np.isfinite(upper):
                        raise ValueError("Opposite-label duplicate points make hard-margin separation infeasible.")
                    candidates = []
                    for endpoint in [lower, upper]:
                        candidate_alphas = alphas.copy()
                        candidate_alphas[second_index] = endpoint
                        candidate_alphas[first_index] = old_first + label_product * (old_second - endpoint)
                        candidates.append((dual_objective(candidate_alphas), endpoint))
                    best_value, new_second = max(candidates)
                    if best_value <= dual_objective(alphas) + 1e-12:
                        continue
                if abs(new_second - old_second) <= 1e-12 * (1 + abs(new_second) + abs(old_second)):
                    continue
                new_first = old_first + label_product * (old_second - new_second)
                first_change, second_change = new_first - old_first, new_second - old_second
                first_bias = bias - errors[first_index] - labels[first_index] * first_change * gram[first_index, first_index] - labels[second_index] * second_change * gram[first_index, second_index]
                second_bias = bias - errors[second_index] - labels[first_index] * first_change * gram[first_index, second_index] - labels[second_index] * second_change * gram[second_index, second_index]
                alphas[first_index], alphas[second_index] = new_first, new_second
                if 1e-10 < new_first < upper_limit - 1e-10:
                    bias = first_bias
                elif 1e-10 < new_second < upper_limit - 1e-10:
                    bias = second_bias
                else:
                    bias = 0.5 * (first_bias + second_bias)
                break
        base_scores = gram @ (alphas * labels)
        free_support = (alphas > 1e-8) & (alphas < upper_limit - 1e-8)
        if np.any(free_support):
            bias = np.mean(labels[free_support] - base_scores[free_support])
        else:
            lower_bias, upper_bias = -np.inf, np.inf
            for sample_index in range(features.shape[0]):
                intercept = labels[sample_index] - base_scores[sample_index]
                if alphas[sample_index] <= 1e-8:
                    if labels[sample_index] > 0:
                        lower_bias = max(lower_bias, intercept)
                    else:
                        upper_bias = min(upper_bias, intercept)
                elif alphas[sample_index] >= upper_limit - 1e-8:
                    if labels[sample_index] > 0:
                        upper_bias = min(upper_bias, intercept)
                    else:
                        lower_bias = max(lower_bias, intercept)
            if np.isfinite(lower_bias) and np.isfinite(upper_bias):
                bias = 0.5 * (lower_bias + upper_bias)
        margins = labels * (base_scores + bias)
        lower_violation = np.where(alphas < upper_limit - 1e-10, np.maximum(1 - margins, 0), 0)
        upper_violation = np.where(alphas > 1e-10, np.maximum(margins - 1, 0), 0)
        if max(lower_violation.max(), upper_violation.max()) <= tolerance:
            return (alphas * labels) @ features, float(bias), alphas, sweep + 1
    raise RuntimeError("SMO did not reach KKT tolerance within its sweep budget.")
"""


def build_svm_from_scratch():
    write_notebook(
        MODULE, "svm_from_scratch.ipynb", "Module 04 — Hard / Soft-Margin SVM from Scratch",
        theory=r"""
        A separating classifier uses $\operatorname{sign}(w^Tx+b)$. Fixing the functional
        margin to one makes the geometric margin $1/\|w\|$, so hard-margin training
        minimizes $\tfrac12\|w\|^2$ subject to $y_i(w^Tx_i+b)\ge1$.
        Soft margin adds $\xi_i\ge0$ and $C\sum_i\xi_i$, with
        $y_i(w^Tx_i+b)\ge1-\xi_i$. Eliminating slack gives hinge loss.

        Stationarity of the Lagrangian yields $w=\sum_i\alpha_i y_i x_i$,
        $\sum_i\alpha_i y_i=0$, and $0\le\alpha_i\le C$ for soft margin.
        The dual maximizes $\sum_i\alpha_i-\tfrac12\sum_{ij}\alpha_i\alpha_j y_i y_j x_i^Tx_j$.
        For hard margin the upper bound is absent, not merely a large finite $C$.
        Only nonzero multipliers contribute to $w$: these are support vectors.

        SMO updates two multipliers because a single-coordinate update cannot preserve
        the equality. Holding the others fixed, curvature is
        $\eta=K_{ii}+K_{jj}-2K_{ij}=\|x_i-x_j\|^2$, and the unclipped update is
        $\alpha_j'=\alpha_j+y_j(E_i-E_j)/\eta$. Clip to the equality-preserving
        interval, then set $\alpha_i'=\alpha_i+y_i y_j(\alpha_j-\alpha_j')$.
        Bias updates enforce a free support vector's unit margin. Zero curvature is
        handled by comparing interval endpoints, including conflicting duplicate points.

        KKT requires margin $\ge1$ at $\alpha=0$, exactly one at $0<\alpha<C$, and
        $\le1$ at $\alpha=C$. We stop on those conditions and compare the dual optimum
        to SciPy's independent constrained optimizer, not to another hand-written SVM.
        Hard margin can be infeasible; nonconvergence is reported, never silently accepted.
        """,
        implementation=SMO,
        verification="""
hard_features = np.vstack([rng.normal(loc=[-1.5, -0.5], scale=0.3, size=(20, 2)),
                           rng.normal(loc=[1.5, 0.5], scale=0.3, size=(20, 2))])
hard_labels = np.repeat([-1., 1.], 20)
soft_features = np.vstack([rng.normal(loc=[-0.8, -0.3], scale=0.9, size=(30, 2)),
                           rng.normal(loc=[0.8, 0.3], scale=0.9, size=(30, 2))])
soft_labels = np.repeat([-1., 1.], 30)
models = []
for features, labels, penalty in [(hard_features, hard_labels, None), (soft_features, soft_labels, 1.)]:
    weights, bias, alphas, sweeps = linear_svm_smo(features, labels, penalty)
    gram = features @ features.T
    dual_loss = lambda candidate: 0.5 * (candidate * labels) @ gram @ (candidate * labels) - candidate.sum()
    dual_gradient = lambda candidate: labels * (gram @ (candidate * labels)) - 1
    upper_bounds = np.inf if penalty is None else penalty
    reference = optimize.minimize(dual_loss, np.zeros(features.shape[0]), jac=dual_gradient, method="SLSQP",
                                  bounds=optimize.Bounds(np.zeros(features.shape[0]), np.full(features.shape[0], upper_bounds)),
                                  constraints=[optimize.LinearConstraint(labels[None, :], 0., 0.)],
                                  options={"ftol": 1e-12, "maxiter": 2000})
    assert reference.success, reference.message
    np.testing.assert_allclose(weights, (reference.x * labels) @ features, atol=2e-3)
    assert abs(dual_loss(alphas) - reference.fun) < 5e-4
    assert abs(alphas @ labels) < 1e-8 and np.min(alphas) >= -1e-10
    margins = labels * (features @ weights + bias)
    slack = np.maximum(0, 1 - margins)
    primal = 0.5 * (weights @ weights) + (0 if penalty is None else penalty * slack.sum())
    dual = -dual_loss(alphas)
    assert abs(primal - dual) < 1e-3
    if penalty is None:
        assert margins.min() >= 1 - 2e-5
    else:
        assert alphas.max() <= penalty + 1e-10
    models.append((features, labels, weights, bias, alphas))
    print("Mode:", "hard" if penalty is None else "soft", "sweeps:", sweeps,
          "support vectors:", int(np.sum(alphas > 1e-7)), "primal–dual gap:", primal - dual)
duplicate_features = np.array([[0., 0.], [0., 0.], [2., 0.], [-2., 0.]])
duplicate_labels = np.array([1., -1., 1., -1.])
duplicate_model = linear_svm_smo(duplicate_features, duplicate_labels, penalty=0.5)
try:
    linear_svm_smo(duplicate_features, duplicate_labels, penalty=None)
except ValueError:
    print("Conflicting duplicates correctly rejected for hard margin; soft margin remains solvable.")
else:
    raise AssertionError("Opposite labels at an identical point cannot be hard-margin separated.")
print("Dual feasibility, margins, primal–dual agreement, and SciPy QP references pass.")
""",
        visualization="""
figure, axes = plt.subplots(1, 2, figsize=(11, 4))
grid_horizontal, grid_vertical = np.meshgrid(np.linspace(-3.5, 3.5, 160), np.linspace(-3, 3, 160))
grid_points = np.column_stack([grid_horizontal.ravel(), grid_vertical.ravel()])
for axis, model, title in zip(axes, models, ["Hard margin: separable", "Soft margin: overlap / slack"]):
    features, labels, weights, bias, alphas = model
    axis.scatter(features[:, 0], features[:, 1], c=labels, cmap="coolwarm", edgecolors="k", s=28)
    support = alphas > 1e-7
    axis.scatter(features[support, 0], features[support, 1], s=100, facecolors="none", edgecolors="green", label="support vectors")
    decision_grid = (grid_points @ weights + bias).reshape(grid_horizontal.shape)
    axis.contour(grid_horizontal, grid_vertical, decision_grid, levels=[-1, 0, 1], colors=["gray", "black", "gray"], linestyles=["--", "-", "--"])
    axis.set(xlabel="feature 1", ylabel="feature 2", title=title, xlim=(-3.5, 3.5), ylim=(-3, 3))
    axis.legend()
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        Fit a synthetic contact-risk classifier from distance and approach velocity.
        Report held-out accuracy **and false-negative rate**: a high aggregate accuracy
        can hide missed dangerous cases. This learned classifier is not a certified
        safety constraint; its margins are not calibrated collision probabilities.
        Any robotics extension still needs independent geometric / actuator limits.
        """,
        application="""
sensor_features = np.column_stack([rng.uniform(0, 2, 100), rng.normal(size=100)])
noisy_risk = 0.8 - sensor_features[:, 0] - 0.3 * sensor_features[:, 1] + rng.normal(scale=0.2, size=100)
sensor_labels = np.where(noisy_risk >= 0, 1., -1.)
risk_weights, risk_bias, risk_alphas, risk_sweeps = linear_svm_smo(sensor_features, sensor_labels, penalty=0.8)
test_features = np.column_stack([rng.uniform(0, 2, 300), rng.normal(size=300)])
test_labels = np.where(0.8 - test_features[:, 0] - 0.3 * test_features[:, 1] >= 0, 1., -1.)
test_predictions = np.where(test_features @ risk_weights + risk_bias >= 0, 1., -1.)
false_negative_rate = np.sum((test_labels == 1) & (test_predictions == -1)) / max(np.sum(test_labels == 1), 1)
print("Held-out synthetic accuracy:", np.mean(test_predictions == test_labels))
print("Held-out synthetic false-negative rate:", false_negative_rate)
""",
        exercises=r"""
        1. Derive both SMO clipping intervals from the equality and box constraints.
        2. Vary $C$ and report margin width, slack, support count, and held-out error.
        3. Extend the Gram matrix and decision function to an RBF kernel; explain why one linear weight vector is then insufficient.

        References: Cortes and Vapnik, *Support-Vector Networks* (1995);
        Platt, *Sequential Minimal Optimization: A Fast Algorithm for Training Support Vector Machines* (1998);
        Boyd and Vandenberghe, *Convex Optimization*, quadratic programming.
        """,
    )


def build_all():
    build_lagrange_multipliers()
    build_duality()
    build_kkt()
    build_svm_from_scratch()


if __name__ == "__main__":
    build_all()
