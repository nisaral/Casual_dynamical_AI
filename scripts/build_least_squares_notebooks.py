"""Build Module 02: projections, least squares, pseudoinverses, and ridge."""
from math_notebook_builder import LINEAR_SOLVE, ORTHONORMAL_COLUMNS, write_notebook

MODULE = "02_least_squares"


def build_projection_geometry():
    write_notebook(
        MODULE, "projection_geometry.ipynb", "Module 02 — Orthogonal Projection Geometry",
        theory=r"""
        A subspace is the set of outputs a linear model can express. Given an orthonormal
        basis $Q\in\mathbb R^{m\times r}$, minimize $\|b-Qc\|_2^2$. Differentiating gives
        $Q^T(Qc-b)=0$, hence $c=Q^Tb$ and the nearest point is $p=QQ^Tb$.

        The projector $P=QQ^T$ is symmetric and idempotent: $P^T=P$, $P^2=P$.
        Therefore $b=Pb+(I-P)b$ is an orthogonal decomposition, and
        $\|b\|^2=\|Pb\|^2+\|(I-P)b\|^2$. For any other point $s$ in the subspace,
        $\|b-s\|^2=\|b-Pb\|^2+\|Pb-s\|^2$: this proves the nearest-point claim.

        If the columns of $A$ are independent, $P=A(A^TA)^{-1}A^T$; if not,
        this inverse does not exist. We instead construct a basis using two-pass
        modified Gram–Schmidt, discarding numerically dependent directions.
        The tolerance is relative to matrix scale; it defines a *numerical* rank.
        Euclidean orthogonality assumes consistent units. Unequal sensor noise calls
        for whitening / a weighted inner product rather than blindly using $QQ^T$.
        """,
        implementation=ORTHONORMAL_COLUMNS + """
def orthogonal_projector(spanning_columns):
    basis = orthonormal_columns(spanning_columns)
    return basis @ basis.T
""",
        verification="""
spanning_columns = np.array([[1., 0.], [1., 1.], [0., 1.]])
query = np.array([2., -1., 3.])
cases = [spanning_columns, np.column_stack([spanning_columns, spanning_columns[:, 0]]),
         np.zeros((3, 2)), np.empty((3, 0)), rng.normal(size=(8, 3))]
for matrix in cases:
    projector = orthogonal_projector(matrix)
    target = rng.normal(size=matrix.shape[0])
    reference = matrix @ np.linalg.lstsq(matrix, target, rcond=1e-12)[0]
    np.testing.assert_allclose(projector, projector.T, atol=1e-12)
    np.testing.assert_allclose(projector @ projector, projector, atol=1e-12)
    np.testing.assert_allclose(projector @ target, reference, atol=1e-10)
    np.testing.assert_allclose(matrix.T @ (target - projector @ target), 0, atol=1e-10)
projection = orthogonal_projector(spanning_columns) @ query
residual = query - projection
np.testing.assert_allclose(query @ query, projection @ projection + residual @ residual)
print("Projector identities, rank-deficient / zero cases, and least-squares references pass.")
print("Projection:", projection, "Distance:", np.linalg.norm(residual))
""",
        visualization="""
figure = plt.figure(figsize=(8, 6))
axis = figure.add_subplot(111, projection="3d")
grid_first, grid_second = np.meshgrid(np.linspace(-2, 3, 12), np.linspace(-2, 3, 12))
plane = spanning_columns[:, 0, None, None] * grid_first + spanning_columns[:, 1, None, None] * grid_second
axis.plot_surface(*plane, alpha=0.2, color="steelblue")
for endpoint, color, label in [(query, "crimson", "query"), (projection, "green", "projection")]:
    axis.quiver(0, 0, 0, *endpoint, color=color, label=label)
axis.plot(*np.column_stack([projection, query]), "k--", label="orthogonal residual")
axis.set(xlabel="coordinate 1", ylabel="coordinate 2", zlabel="coordinate 3", title="Nearest point in a plane")
axis.legend()
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        A local linearized robot constraint $n^Tv=0$ admits velocities only in a tangent
        plane. Project a desired velocity onto that plane to get the closest feasible
        instantaneous command. This is a local equality constraint, **not** collision
        avoidance or a hardware safety controller. Module 04 extends this idea to inequalities.
        """,
        application="""
allowed_directions = np.array([[1., 0.], [-1., 0.], [0., 1.]])
constraint_normal = np.array([1., 1., 0.])
desired_velocity = np.array([2., 1., -0.5])
feasible_velocity = orthogonal_projector(allowed_directions) @ desired_velocity
np.testing.assert_allclose(constraint_normal @ feasible_velocity, 0, atol=1e-12)
print("Desired velocity:", desired_velocity, "Feasible tangent velocity:", feasible_velocity)
""",
        exercises=r"""
        1. Change the subspace to a line. Explain why the projector has rank one.
        2. Derive the weighted projection after whitening with a positive-definite covariance.
        3. Vary the dependence tolerance; distinguish exact rank from numerical rank.

        References: Strang, *Introduction to Linear Algebra*, orthogonality / least squares;
        Boyd and Vandenberghe, *Convex Optimization*, projections onto convex sets.
        """,
    )


def build_normal_equations():
    write_notebook(
        MODULE, "normal_equations.ipynb", "Module 02 — Normal Equations and Numerical Conditioning",
        theory=r"""
        For $f(\theta)=\tfrac12\|A\theta-b\|^2$, expansion yields
        $f=\tfrac12\theta^TA^TA\theta-\theta^TA^Tb+\tfrac12 b^Tb$.
        Thus $\nabla f=A^T(A\theta-b)$ and $\nabla^2 f=A^TA\succeq0$.
        A stationary point solves $A^TA\theta=A^Tb$. Geometrically its residual is
        orthogonal to every column: the model output is the projection of $b$.

        The minimizer is unique precisely when $A$ has full column rank. We implement
        partial-pivot Gaussian elimination, **solve** the normal system, and never form
        an explicit inverse. Rank-deficient normal equations are deliberately rejected;
        the next notebook constructs their minimum-norm solution.

        With thin QR, $A=QR$, the same problem becomes $R\theta=Q^Tb$.
        For full column rank, $\kappa_2(A^TA)=\kappa_2(A)^2$: forming the Gram matrix
        can destroy accuracy before the linear solve starts. QR / SVD are preferable
        in production. A small residual alone does not certify accurate coefficients.
        """,
        implementation=LINEAR_SOLVE + ORTHONORMAL_COLUMNS + """
def normal_equation_fit(design, targets):
    return solve_linear_system(design.T @ design, design.T @ targets)

def qr_fit(design, targets):
    basis = orthonormal_columns(design)
    if basis.shape[1] != design.shape[1]:
        raise np.linalg.LinAlgError("Full column rank is required.")
    return solve_linear_system(basis.T @ design, basis.T @ targets)
""",
        verification="""
for row_count, column_count in [(30, 3), (8, 8), (100, 6)]:
    design = rng.normal(size=(row_count, column_count))
    targets = rng.normal(size=(row_count, 2))
    reference = np.linalg.lstsq(design, targets, rcond=None)[0]
    for fitted in [normal_equation_fit(design, targets), qr_fit(design, targets)]:
        np.testing.assert_allclose(fitted, reference, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(design.T @ (design @ fitted - targets), 0, atol=1e-9)
try:
    normal_equation_fit(np.ones((5, 2)), np.ones(5))
except np.linalg.LinAlgError:
    print("Rank-deficient normal system correctly rejected.")
else:
    raise AssertionError("A singular normal system must not be accepted.")
print("Vector / multiple-target least-squares references pass.")
""",
        visualization="""
input_values = np.linspace(-1, 1, 40)
fit_design = np.column_stack([np.ones_like(input_values), input_values])
observations = 0.5 + 1.8 * input_values + rng.normal(scale=0.25, size=input_values.size)
coefficients = normal_equation_fit(fit_design, observations)
conditions = np.logspace(0, 6, 13)
normal_errors, qr_errors = [], []
left_basis = np.linalg.qr(rng.normal(size=(30, 4)))[0]
right_basis = np.linalg.qr(rng.normal(size=(4, 4)))[0]
known_coefficients = np.array([1., -2., 0.5, 3.])
for condition in conditions:
    ill_design = (left_basis * np.geomspace(1, 1 / condition, 4)) @ right_basis.T
    exact_targets = ill_design @ known_coefficients
    normal_errors.append(np.linalg.norm(normal_equation_fit(ill_design, exact_targets) - known_coefficients))
    qr_errors.append(np.linalg.norm(qr_fit(ill_design, exact_targets) - known_coefficients))
figure, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(input_values, observations, label="noisy observations")
axes[0].plot(input_values, fit_design @ coefficients, color="crimson", label="least-squares fit")
axes[0].set(xlabel="input", ylabel="target", title="Linear fit")
axes[1].loglog(conditions, np.maximum(normal_errors, 1e-16), "o-", label="normal equations")
axes[1].loglog(conditions, np.maximum(qr_errors, 1e-16), "s-", label="two-pass QR")
axes[1].set(xlabel="condition number of design", ylabel="coefficient error", title="Conditioning matters")
for axis in axes:
    axis.legend()
    axis.grid(alpha=0.25)
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        Fit a linear controlled transition $x_{t+1}=Fx_t+Bu_t+\epsilon_t$ using offline
        transitions. This is system identification: the simplest learned world model.
        The experiment is one-step prediction under independent synthetic inputs;
        it does not yet establish closed-loop stability or extrapolation.
        """,
        application="""
transition = np.array([[0.9, 0.1], [-0.05, 0.8]])
control_map = np.array([[0.2], [0.4]])
states = rng.normal(size=(600, 2))
controls = rng.normal(size=(600, 1))
next_states = states @ transition.T + controls @ control_map.T + rng.normal(scale=0.01, size=(600, 2))
transition_design = np.column_stack([states, controls])
identified = normal_equation_fit(transition_design, next_states)
np.testing.assert_allclose(identified, np.vstack([transition.T, control_map.T]), atol=0.003)
print("Identified controlled transition coefficients:", identified)
print("One-step training MSE:", np.mean((transition_design @ identified - next_states) ** 2))
""",
        exercises=r"""
        1. Explain why solving a system is better than explicitly computing its inverse.
        2. Add a duplicate feature. Compare normal equations, QR, and the next notebook's pseudoinverse.
        3. Fit on one action range and evaluate outside it; distinguish interpolation from reliable control.

        References: Strang, *Introduction to Linear Algebra*; Golub and Van Loan,
        *Matrix Computations*, least squares and conditioning.
        """,
    )


def build_pseudoinverse():
    write_notebook(
        MODULE, "pseudoinverse.ipynb", "Module 02 — Moore–Penrose Pseudoinverse and Minimum Norm",
        theory=r"""
        For $A=U\Sigma V^T$, define $A^+=V\Sigma^+U^T$, reciprocating only nonzero
        singular values. Then $AA^+$ projects onto the column space and $A^+A$ onto
        the row space. The four Penrose equations are $AA^+A=A$, $A^+AA^+=A^+$,
        $(AA^+)^T=AA^+$, and $(A^+A)^T=A^+A$; together they specify a unique inverse.

        Every least-squares solution is $\theta=A^+b+(I-A^+A)z$. The two terms are
        orthogonal, so $\|\theta\|^2=\|A^+b\|^2+\|(I-A^+A)z\|^2$.
        This proves that $A^+b$ uniquely minimizes coefficient norm among all residual
        minimizers, including inconsistent / underdetermined problems.

        Rather than call an SVD solver, implement **Greville's column recursion**.
        Given the current inverse $G$ and a new column $a$, let $d=Ga$, $c=a-Ad$.
        If $c\ne0$, set $q^T=c^T/(c^Tc)$; otherwise set
        $q^T=d^TG/(1+d^Td)$. The updated inverse is $[G-dq^T;\ q^T]$.
        The first branch adds a new orthogonal direction; the second distributes a
        dependent column's coefficient to preserve minimum norm. Substitution into
        the Penrose identities verifies the update (including the initial empty matrix).

        A relative cutoff distinguishes zero from small residuals. This educational
        recursion is order / conditioning sensitive; production implementations prefer
        a direct SVD with an explicit singular-value cutoff. Tiny singular values can
        amplify measurement noise, motivating damped inverses / ridge.
        """,
        implementation="""
def greville_pseudoinverse(matrix, relative_tolerance=1e-10):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("Expected a matrix.")
    inverse = np.zeros((0, matrix.shape[0]))
    threshold = relative_tolerance * max(np.linalg.norm(matrix), np.finfo(float).tiny)
    for column_index in range(matrix.shape[1]):
        column = matrix[:, column_index]
        coordinates = inverse @ column
        residual = column - matrix[:, :column_index] @ coordinates
        if np.linalg.norm(residual) > threshold:
            new_row = residual / (residual @ residual)
        else:
            new_row = (coordinates @ inverse) / (1 + coordinates @ coordinates)
        inverse = np.vstack([inverse - np.outer(coordinates, new_row), new_row])
    return inverse
""",
        verification="""
base_matrix = rng.normal(size=(7, 3))
cases = [base_matrix, rng.normal(size=(3, 7)), np.zeros((4, 3)),
         np.column_stack([base_matrix, base_matrix[:, 0] - 2 * base_matrix[:, 1]]),
         np.empty((4, 0))]
for matrix in cases:
    inverse = greville_pseudoinverse(matrix)
    reference = np.linalg.pinv(matrix, rcond=1e-10)
    np.testing.assert_allclose(inverse, reference, atol=1e-9, rtol=1e-9)
    np.testing.assert_allclose(matrix @ inverse @ matrix, matrix, atol=1e-9)
    np.testing.assert_allclose(inverse @ matrix @ inverse, inverse, atol=1e-9)
    np.testing.assert_allclose(matrix @ inverse, (matrix @ inverse).T, atol=1e-9)
    np.testing.assert_allclose(inverse @ matrix, (inverse @ matrix).T, atol=1e-9)
for scale in [1e-6, 1e6]:
    np.testing.assert_allclose(greville_pseudoinverse(scale * base_matrix) * scale,
                               greville_pseudoinverse(base_matrix), atol=1e-9)
under_matrix = np.array([[1., 2., 0.], [0., 1., 1.]])
under_target = np.array([1., -2.])
under_inverse = greville_pseudoinverse(under_matrix)
minimum_norm = under_inverse @ under_target
alternative = minimum_norm + (np.eye(3) - under_inverse @ under_matrix) @ rng.normal(size=3)
np.testing.assert_allclose(under_matrix @ alternative, under_target, atol=1e-10)
assert np.linalg.norm(minimum_norm) <= np.linalg.norm(alternative) + 1e-10
print("All four Penrose identities, scale tests, references, and minimum-norm check pass.")
""",
        visualization="""
line_matrix = np.array([[1., 2.]])
line_solution = greville_pseudoinverse(line_matrix) @ np.array([1.])
first_coordinate = np.linspace(-1.5, 2, 200)
circle_angle = np.linspace(0, 2 * np.pi, 200)
figure, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(first_coordinate, (1 - first_coordinate) / 2, label="all exact solutions")
axes[0].plot(np.linalg.norm(line_solution) * np.cos(circle_angle),
             np.linalg.norm(line_solution) * np.sin(circle_angle), "--", label="minimum-norm circle")
axes[0].scatter(*line_solution, color="crimson", label="pseudoinverse solution")
axes[0].set(xlabel="coefficient 1", ylabel="coefficient 2", title="Closest solution to the origin", aspect="equal")
singular_values = np.array([3., 1., 0.1, 0.01])
axes[1].loglog(singular_values, 1 / singular_values, "o-")
axes[1].set(xlabel="singular value", ylabel="inverse gain", title="Small directions amplify noise")
axes[0].legend()
for axis in axes:
    axis.grid(alpha=0.25)
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        For a three-joint planar arm, $v=J(q)\dot q$ maps joint velocities to a 2D
        end-effector velocity. The pseudoinverse produces the smallest joint command
        realizing the desired velocity; a nullspace command can change posture without
        changing instantaneous end-effector motion. Near a singular arm configuration,
        use damping and explicit actuator / safety constraints instead.
        """,
        application="""
joint_angles = np.array([0.4, -0.8, 0.6])
link_lengths = np.array([1., 0.8, 0.5])
absolute_angles = np.cumsum(joint_angles)
arm_jacobian = np.zeros((2, 3))
for joint_index in range(3):
    arm_jacobian[0, joint_index] = -np.sum(link_lengths[joint_index:] * np.sin(absolute_angles[joint_index:]))
    arm_jacobian[1, joint_index] = np.sum(link_lengths[joint_index:] * np.cos(absolute_angles[joint_index:]))
desired_tip_velocity = np.array([0.1, -0.05])
arm_inverse = greville_pseudoinverse(arm_jacobian)
joint_velocity = arm_inverse @ desired_tip_velocity
null_command = (np.eye(3) - arm_inverse @ arm_jacobian) @ np.array([0.1, -0.2, 0.1])
np.testing.assert_allclose(arm_jacobian @ joint_velocity, desired_tip_velocity, atol=1e-10)
np.testing.assert_allclose(arm_jacobian @ null_command, 0, atol=1e-10)
print("Minimum-norm joint velocity:", joint_velocity, "Nullspace posture command:", null_command)
""",
        exercises=r"""
        1. Derive the row-space / nullspace orthogonality used in the minimum-norm proof.
        2. Make the arm nearly straight. Measure singular values and joint-command amplification.
        3. Compare column orders and cutoffs on a nearly dependent matrix; explain the limitations of Greville recursion.

        References: Ben-Israel and Greville, *Generalized Inverses*; Strang,
        *Introduction to Linear Algebra*; Lynch and Park, *Modern Robotics*, Jacobians.
        """,
    )


def build_ridge_regression():
    write_notebook(
        MODULE, "ridge_regression.ipynb", "Module 02 — Ridge Regression, Tikhonov, and Bayesian MAP",
        theory=r"""
        Minimize $f(\theta)=\tfrac12\|A\theta-b\|^2+\tfrac\lambda2\|\theta\|^2$.
        Stationarity gives $(A^TA+\lambda I)\theta=A^Tb$. For $\lambda>0$ this
        system is positive definite even for rank-deficient $A$, so the minimizer is unique.
        An unpenalized intercept requires centering the data or replacing $I$ with a
        penalty matrix whose intercept entry is zero; our examples use centered / no-intercept data.

        In SVD coordinates, ridge multiplies $u_i^Tb$ by $s_i/(s_i^2+\lambda)$.
        Compared with $1/s_i$, the coefficient shrinkage factor is
        $s_i^2/(s_i^2+\lambda)$: weakly observed directions are suppressed most strongly.
        The price is bias; the benefit is lower variance and controlled inverse gain.

        Under $b\mid\theta\sim\mathcal N(A\theta,\sigma^2I)$ and
        $\theta\sim\mathcal N(0,\tau^2I)$, the negative log posterior is the ridge
        objective divided by $\sigma^2$, with $\lambda=\sigma^2/\tau^2$.
        The posterior mean equals the MAP solution, and its covariance is
        $\sigma^2(A^TA+\lambda I)^{-1}$. This is an exact Gaussian result, not a
        general justification for interpreting arbitrary neural-network weight decay as a posterior.

        Standardize features using training statistics. Select $\lambda$ on validation
        data, then report a separate held-out test error. Never tune on the test set.
        """,
        implementation=LINEAR_SOLVE + """
def ridge_fit(design, targets, penalty):
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("The ridge penalty must be finite and nonnegative.")
    gram = design.T @ design + penalty * np.eye(design.shape[1])
    return solve_linear_system(gram, design.T @ targets)
""",
        verification="""
ridge_design = rng.normal(size=(30, 5))
ridge_targets = ridge_design @ np.array([1., -2., 0.5, 0., 0.]) + rng.normal(scale=0.5, size=30)
for penalty in [0., 0.1, 2., 100.]:
    fitted = ridge_fit(ridge_design, ridge_targets, penalty)
    reference = np.linalg.solve(ridge_design.T @ ridge_design + penalty * np.eye(5), ridge_design.T @ ridge_targets)
    np.testing.assert_allclose(fitted, reference, atol=1e-11)
    np.testing.assert_allclose(ridge_design.T @ (ridge_design @ fitted - ridge_targets) + penalty * fitted, 0, atol=1e-10)
np.testing.assert_allclose(ridge_fit(ridge_design, ridge_targets, 0), np.linalg.lstsq(ridge_design, ridge_targets, rcond=None)[0])
dependent_design = np.column_stack([ridge_design, ridge_design[:, 0]])
assert np.isfinite(ridge_fit(dependent_design, ridge_targets, 0.1)).all()
noise_variance, prior_variance = 0.25, 2.
map_penalty = noise_variance / prior_variance
posterior_precision = ridge_design.T @ ridge_design / noise_variance + np.eye(5) / prior_variance
posterior_mean = np.linalg.solve(posterior_precision, ridge_design.T @ ridge_targets / noise_variance)
np.testing.assert_allclose(ridge_fit(ridge_design, ridge_targets, map_penalty), posterior_mean)
print("Ridge stationarity, rank-deficient case, OLS limit, and Gaussian MAP equivalence pass.")
""",
        visualization="""
penalties = np.logspace(-3, 4, 80)
coefficient_path = np.array([ridge_fit(ridge_design, ridge_targets, penalty) for penalty in penalties])
figure, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].semilogx(penalties, coefficient_path)
axes[0].set(xlabel="penalty", ylabel="coefficient", title="Regularization path")
singular_grid = np.logspace(-3, 2, 200)
for penalty in [0., 0.1, 1.]:
    axes[1].loglog(singular_grid, singular_grid / (singular_grid ** 2 + penalty), label=f"penalty={penalty}")
axes[1].set(xlabel="singular value", ylabel="inverse gain", title="Damping the weak directions")
axes[1].legend()
for axis in axes:
    axis.grid(alpha=0.25)
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        A data-poor reward / dynamics head can overfit many latent features. Here a
        synthetic noisy linear reward head is fitted on 24 transitions. A validation
        split selects the penalty, while an untouched test split evaluates prediction.
        This is a controlled small-data example, not evidence of sim-to-real transfer.
        """,
        application="""
feature_count = 18
reward_coefficients = np.exp(-np.arange(feature_count) / 3)
train_features = rng.normal(size=(24, feature_count))
validation_features = rng.normal(size=(100, feature_count))
test_features = rng.normal(size=(300, feature_count))
train_rewards = train_features @ reward_coefficients + rng.normal(scale=1., size=24)
validation_rewards = validation_features @ reward_coefficients + rng.normal(scale=1., size=100)
test_rewards = test_features @ reward_coefficients + rng.normal(scale=1., size=300)
candidate_penalties = np.logspace(-3, 3, 40)
candidate_heads = [ridge_fit(train_features, train_rewards, penalty) for penalty in candidate_penalties]
validation_errors = [np.mean((validation_features @ head - validation_rewards) ** 2) for head in candidate_heads]
selected_index = int(np.argmin(validation_errors))
selected_head = candidate_heads[selected_index]
ols_head = ridge_fit(train_features, train_rewards, 0)
print("Validation-selected penalty:", candidate_penalties[selected_index])
print("Held-out test MSE, OLS:", np.mean((test_features @ ols_head - test_rewards) ** 2))
print("Held-out test MSE, ridge:", np.mean((test_features @ selected_head - test_rewards) ** 2))
assert np.isfinite(selected_head).all()
""",
        exercises=r"""
        1. Derive the augmented least-squares formulation $[A;\sqrt\lambda I]\theta\approx[b;0]$.
        2. Add an intercept and demonstrate why it should generally not be penalized.
        3. Compare posterior variance to empirical variation across repeated noisy datasets.

        References: Bishop, *Pattern Recognition and Machine Learning*, linear regression;
        Murphy, *Probabilistic Machine Learning: An Introduction*, Bayesian linear models.
        """,
    )


def build_all():
    build_projection_geometry()
    build_normal_equations()
    build_pseudoinverse()
    build_ridge_regression()


if __name__ == "__main__":
    build_all()
