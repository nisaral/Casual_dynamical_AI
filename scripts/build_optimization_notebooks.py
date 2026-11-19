"""Build Module 03: first/second-order and trust-region optimization."""
from math_notebook_builder import LINEAR_SOLVE, write_notebook

MODULE = "03_optimization"

ROSENBROCK = """
def rosenbrock(point):
    horizontal, vertical = point
    return 100 * (vertical - horizontal ** 2) ** 2 + (1 - horizontal) ** 2

def rosenbrock_gradient(point):
    horizontal, vertical = point
    return np.array([-400 * horizontal * (vertical - horizontal ** 2) - 2 * (1 - horizontal),
                     200 * (vertical - horizontal ** 2)])

def rosenbrock_hessian(point):
    horizontal, vertical = point
    return np.array([[1200 * horizontal ** 2 - 400 * vertical + 2, -400 * horizontal],
                     [-400 * horizontal, 200.]])
"""

EXPONENTIAL_MODEL = """
sample_times = np.linspace(0, 3, 80)
true_parameters = np.array([2., -0.7, 0.3])
measurements = true_parameters[0] * np.exp(true_parameters[1] * sample_times) + true_parameters[2]
measurements += rng.normal(scale=0.02, size=sample_times.size)

def exponential_residual(parameters):
    amplitude, rate, offset = parameters
    return amplitude * np.exp(rate * sample_times) + offset - measurements

def exponential_jacobian(parameters):
    amplitude, rate, offset = parameters
    exponential = np.exp(rate * sample_times)
    return np.column_stack([exponential, amplitude * sample_times * exponential, np.ones_like(sample_times)])
"""


def build_gradient_descent():
    write_notebook(
        MODULE, "gradient_descent.ipynb", "Module 03 — Gradient Descent, Smoothness, and Momentum",
        theory=r"""
        If $\nabla f$ is $L$-Lipschitz, the descent lemma follows by integrating the
        gradient along a segment: $f(x+p)\le f(x)+\nabla f(x)^Tp+\tfrac L2\|p\|^2$.
        With $p=-\eta\nabla f(x)$, the decrease is at least
        $\eta(1-L\eta/2)\|\nabla f(x)\|^2$ for $0<\eta<2/L$.

        For a positive-definite quadratic $f=\tfrac12(x-x_*)^TH(x-x_*)$, the error
        obeys $e_{k+1}=(I-\eta H)e_k$. Each eigenmode contracts by $1-\eta\lambda_i$.
        Thus $0<\eta<2/\lambda_{\max}$ gives convergence; the best fixed step is
        $2/(L+\mu)$ and its contraction factor is $(L-\mu)/(L+\mu)$.
        Poor conditioning $L/\mu$ produces slow progress / zigzags.

        Polyak heavy-ball adds velocity: $v_{k+1}=\beta v_k-\eta g_k$,
        $x_{k+1}=x_k+v_{k+1}$. On an SPD quadratic its optimal constants are
        $\eta=4/(\sqrt L+\sqrt\mu)^2$ and
        $\beta=((\sqrt L-\sqrt\mu)/(\sqrt L+\sqrt\mu))^2$.
        This is a second-order discrete dynamical system. These constants are **not**
        a universal stability guarantee for nonlinear objectives, stochastic gradients,
        or changing curvature; momentum can increase the objective temporarily.
        """,
        implementation="""
def gradient_descent(objective, gradient, initial, step_size, momentum=0., tolerance=1e-9, max_iterations=2000):
    if not np.isfinite(step_size) or step_size <= 0 or not 0 <= momentum < 1:
        raise ValueError("Use a positive finite step and momentum in [0, 1).")
    point = np.array(initial, dtype=float, copy=True)
    velocity = np.zeros_like(point)
    trajectory = [point.copy()]
    for iteration in range(max_iterations):
        current_gradient = gradient(point)
        if np.linalg.norm(current_gradient) <= tolerance:
            break
        velocity = momentum * velocity - step_size * current_gradient
        point = point + velocity
        if not np.isfinite(point).all() or not np.isfinite(objective(point)):
            raise FloatingPointError("The iterate diverged.")
        trajectory.append(point.copy())
    return point, np.array(trajectory)
""",
        verification="""
quadratic_hessian = np.array([[20.5, -19.5], [-19.5, 20.5]])
quadratic_minimum = np.array([1., -2.])
def quadratic_objective(point):
    displacement = point - quadratic_minimum
    return 0.5 * displacement @ quadratic_hessian @ displacement
def quadratic_gradient(point):
    return quadratic_hessian @ (point - quadratic_minimum)
smallest_curvature, largest_curvature = np.linalg.eigvalsh(quadratic_hessian)
gd_solution, gd_path = gradient_descent(quadratic_objective, quadratic_gradient, [4., 3.], 1 / largest_curvature)
optimal_step = 4 / (np.sqrt(largest_curvature) + np.sqrt(smallest_curvature)) ** 2
optimal_momentum = ((np.sqrt(largest_curvature) - np.sqrt(smallest_curvature)) /
                    (np.sqrt(largest_curvature) + np.sqrt(smallest_curvature))) ** 2
momentum_solution, momentum_path = gradient_descent(quadratic_objective, quadratic_gradient, [4., 3.], optimal_step, optimal_momentum)
reference = optimize.minimize(quadratic_objective, [4., 3.], jac=quadratic_gradient, method="BFGS", options={"gtol": 1e-9})
for solution in [gd_solution, momentum_solution]:
    np.testing.assert_allclose(solution, quadratic_minimum, atol=1e-8)
    np.testing.assert_allclose(solution, reference.x, atol=1e-7)
assert np.all(np.diff([quadratic_objective(point) for point in gd_path]) <= 1e-10)
assert len(momentum_path) < len(gd_path)
print("GD iterations:", len(gd_path) - 1, "Heavy-ball iterations:", len(momentum_path) - 1)
print("Stationarity, monotone GD descent, and SciPy reference pass.")
""",
        visualization="""
horizontal, vertical = np.meshgrid(np.linspace(-3, 5, 180), np.linspace(-5, 4, 180))
displacements = np.stack([horizontal - quadratic_minimum[0], vertical - quadratic_minimum[1]], axis=-1)
surface = 0.5 * np.einsum("...i,ij,...j->...", displacements, quadratic_hessian, displacements)
figure, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].contour(horizontal, vertical, surface, levels=20)
for path, label in [(gd_path, "GD"), (momentum_path, "heavy-ball")]:
    axes[0].plot(path[:, 0], path[:, 1], ".-", label=label)
    axes[1].semilogy(np.maximum([quadratic_objective(point) for point in path], 1e-20), label=label)
axes[0].set(xlabel="parameter 1", ylabel="parameter 2", title="Anisotropic loss geometry")
axes[1].set(xlabel="iteration", ylabel="objective gap", title="Memory accelerates a quadratic")
for axis in axes:
    axis.legend()
    axis.grid(alpha=0.25)
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        Train a linear next-state predictor with batch gradient descent. For
        $f(W)=\|XW-Y\|_F^2/(2n)$ the gradient is $X^T(XW-Y)/n$ and
        $L=\lambda_{\max}(X^TX)/n$. This ties learning-rate stability directly to
        the spectrum of a dynamics-training dataset.
        """,
        application="""
transition_features = rng.normal(size=(200, 3))
known_dynamics = np.array([[0.9, 0.1], [-0.1, 0.8], [0.3, 0.2]])
transition_targets = transition_features @ known_dynamics
sample_count = transition_features.shape[0]
def dynamics_loss(coefficients):
    return 0.5 * np.sum((transition_features @ coefficients - transition_targets) ** 2) / sample_count
def dynamics_gradient(coefficients):
    return transition_features.T @ (transition_features @ coefficients - transition_targets) / sample_count
dynamics_smoothness = np.linalg.eigvalsh(transition_features.T @ transition_features)[-1] / sample_count
learned_dynamics, dynamics_path = gradient_descent(dynamics_loss, dynamics_gradient, np.zeros((3, 2)), 1 / dynamics_smoothness)
np.testing.assert_allclose(learned_dynamics, known_dynamics, atol=1e-8)
print("Recovered linear world-model weights; final MSE:", 2 * dynamics_loss(learned_dynamics))
""",
        exercises=r"""
        1. Use a step just above $2/L$; predict which eigenmode becomes unstable.
        2. Derive heavy-ball's characteristic polynomial for one eigenmode.
        3. Scale one feature by 100 and measure the effect on convergence; then standardize.

        References: Nocedal and Wright, *Numerical Optimization*, line-search methods;
        Polyak, *Introduction to Optimization*, heavy-ball method.
        """,
    )


def build_newton_method():
    write_notebook(
        MODULE, "newton_method.ipynb", "Module 03 — Newton's Method and Globalization",
        theory=r"""
        Approximate $f(x+p)$ by $f(x)+g^Tp+\tfrac12p^THp$. A stationary model step
        solves $Hp=-g$. For $H\succ0$ it is the model minimizer and a descent direction,
        since $g^Tp=-g^TH^{-1}g<0$. An SPD quadratic is solved in one exact Newton step.

        Near a nondegenerate minimizer, a Lipschitz-continuous Hessian and sufficiently
        close initialization give quadratic local convergence. Far away, the Hessian
        may be indefinite or singular and a full step may increase the objective.
        The implementation shifts the Hessian until it gets a descent direction,
        then applies Armijo backtracking: accept $f(x+\alpha p)\le f(x)+c\alpha g^Tp$.
        A gradient-direction fallback handles an unresolved curvature solve.

        Newton is also root finding on $\nabla f=0$, which by itself cannot distinguish
        minima from saddles. The descent / curvature checks are essential. Computing
        and solving a dense Hessian costs quadratic storage / cubic factorization;
        large neural networks usually need quasi-Newton or Hessian-vector methods.
        """,
        implementation=LINEAR_SOLVE + ROSENBROCK + """
def damped_newton(objective, gradient, hessian, initial, tolerance=1e-9, max_iterations=100):
    point = np.array(initial, dtype=float, copy=True)
    trajectory = [point.copy()]
    for iteration in range(max_iterations):
        current_gradient = gradient(point)
        if np.linalg.norm(current_gradient) <= tolerance:
            break
        curvature = hessian(point)
        shift = 0.
        direction = -current_gradient
        for shift_attempt in range(16):
            try:
                candidate_direction = solve_linear_system(curvature + shift * np.eye(point.size), -current_gradient)
                if current_gradient @ candidate_direction < 0:
                    direction = candidate_direction
                    break
            except np.linalg.LinAlgError:
                pass
            shift = 1e-6 if shift == 0 else 10 * shift
        step_size = 1.
        current_value = objective(point)
        for backtrack in range(40):
            candidate = point + step_size * direction
            if objective(candidate) <= current_value + 1e-4 * step_size * (current_gradient @ direction):
                point = candidate
                break
            step_size *= 0.5
        else:
            raise RuntimeError("Armijo line search failed.")
        trajectory.append(point.copy())
    return point, np.array(trajectory)
""",
        verification="""
solution, newton_path = damped_newton(rosenbrock, rosenbrock_gradient, rosenbrock_hessian, [-1.2, 1.])
reference = optimize.minimize(rosenbrock, [-1.2, 1.], jac=rosenbrock_gradient, method="BFGS", options={"gtol": 1e-9})
np.testing.assert_allclose(solution, [1., 1.], atol=1e-7)
np.testing.assert_allclose(solution, reference.x, atol=1e-6)
assert np.linalg.norm(rosenbrock_gradient(solution)) < 1e-7
assert np.all(np.diff([rosenbrock(point) for point in newton_path]) <= 1e-10)
probe = np.array([-0.3, 0.8])
epsilon = 1e-5
numerical_hessian = np.column_stack([(rosenbrock_gradient(probe + epsilon * direction) -
                                    rosenbrock_gradient(probe - epsilon * direction)) / (2 * epsilon)
                                   for direction in np.eye(2)])
np.testing.assert_allclose(rosenbrock_hessian(probe), numerical_hessian, atol=1e-6)
quadratic_matrix = np.array([[4., 1.], [1., 3.]])
quadratic_target = np.array([2., -1.])
quadratic_loss = lambda point: 0.5 * (point - quadratic_target) @ quadratic_matrix @ (point - quadratic_target)
quadratic_grad = lambda point: quadratic_matrix @ (point - quadratic_target)
quadratic_solution, quadratic_path = damped_newton(quadratic_loss, quadratic_grad, lambda point: quadratic_matrix, [0., 0.])
np.testing.assert_allclose(quadratic_solution, quadratic_target)
assert len(quadratic_path) == 2
print("One-step quadratic convergence, Hessian finite differences, and Rosenbrock / SciPy checks pass.")
""",
        visualization="""
horizontal, vertical = np.meshgrid(np.linspace(-1.6, 1.4, 200), np.linspace(-0.5, 1.8, 200))
surface = 100 * (vertical - horizontal ** 2) ** 2 + (1 - horizontal) ** 2
figure, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].contour(horizontal, vertical, surface, levels=np.logspace(-1, 3, 18))
axes[0].plot(newton_path[:, 0], newton_path[:, 1], "o-", markersize=3, color="crimson")
axes[0].set(xlabel="parameter 1", ylabel="parameter 2", title="Damped Newton in the curved valley")
axes[1].semilogy(np.maximum([rosenbrock(point) for point in newton_path], 1e-20), "o-")
axes[1].set(xlabel="accepted iteration", ylabel="objective", title="Globalization before local acceleration")
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        Fit a probabilistic contact classifier from synthetic distance / velocity
        features. Logistic loss has a positive-semidefinite Hessian; adding a Gaussian
        prior makes it positive definite. This is a small belief / reward-model component,
        not a verified detector suitable for real robot safety decisions.
        """,
        application="""
sensor_features = np.column_stack([np.ones(300), rng.normal(size=(300, 2))])
true_contact_weights = np.array([-0.5, 1.8, -1.1])
contact_probabilities = np.exp(-np.logaddexp(0, -(sensor_features @ true_contact_weights)))
contact_labels = (rng.random(300) < contact_probabilities).astype(float)
prior_precision = 0.2
def contact_loss(weights):
    logits = sensor_features @ weights
    return np.sum(np.logaddexp(0, logits) - contact_labels * logits) + 0.5 * prior_precision * (weights @ weights)
def contact_gradient(weights):
    probabilities = np.exp(-np.logaddexp(0, -(sensor_features @ weights)))
    return sensor_features.T @ (probabilities - contact_labels) + prior_precision * weights
def contact_hessian(weights):
    probabilities = np.exp(-np.logaddexp(0, -(sensor_features @ weights)))
    return sensor_features.T @ ((probabilities * (1 - probabilities))[:, None] * sensor_features) + prior_precision * np.eye(3)
contact_weights, contact_path = damped_newton(contact_loss, contact_gradient, contact_hessian, np.zeros(3), tolerance=1e-7)
assert np.linalg.norm(contact_gradient(contact_weights)) < 1e-6
contact_reference = optimize.minimize(contact_loss, np.zeros(3), jac=contact_gradient, method="BFGS")
np.testing.assert_allclose(contact_weights, contact_reference.x, atol=1e-5)
print("Contact-model weights:", contact_weights, "Gradient norm:", np.linalg.norm(contact_gradient(contact_weights)))
""",
        exercises=r"""
        1. Disable backtracking and compare objectives from several initial points.
        2. Start at a saddle of an indefinite quadratic; explain why an unmodified Newton step is unsafe.
        3. Replace the explicit Hessian with a Hessian-vector product and discuss scalability.

        References: Nocedal and Wright, *Numerical Optimization*, Newton / line-search methods;
        Bishop, *Pattern Recognition and Machine Learning*, logistic regression.
        """,
    )


def build_gauss_newton():
    write_notebook(
        MODULE, "gauss_newton.ipynb", "Module 03 — Gauss–Newton for Nonlinear Least Squares",
        theory=r"""
        For $f(x)=\tfrac12\sum_i r_i(x)^2$, the Jacobian $J_{ij}=\partial r_i/\partial x_j$
        gives $\nabla f=J^Tr$ and
        $\nabla^2f=J^TJ+\sum_i r_i\nabla^2 r_i$.
        Linearizing $r(x+p)\approx r(x)+Jp$ and minimizing its squared norm yields
        $J^TJp=-J^Tr$. This is Newton with residual-curvature terms dropped.

        The approximation is strongest when residuals are small or nearly linear.
        If $J$ has full column rank, $J^TJ$ is positive definite and the direction is
        descent whenever $J^Tr\ne0$. Backtracking globalizes the step. Rank-deficient
        Jacobians require a pseudoinverse or damping, not an unguarded normal solve.
        Forming $J^TJ$ also squares conditioning; production solvers prefer QR / SVD.

        We fit $a\exp(kt)+c$. Its Jacobian columns are $\exp(kt)$,
        $at\exp(kt)$, and $1$. When $k\approx0$, amplitude and offset are hard to
        distinguish: this is identifiability, not just a poor optimizer. The checks
        compare analytic derivatives to finite differences and the solution to SciPy.
        """,
        implementation=LINEAR_SOLVE + EXPONENTIAL_MODEL + """
def gauss_newton(residual_function, jacobian_function, initial, tolerance=1e-8, max_iterations=100):
    point = np.array(initial, dtype=float, copy=True)
    trajectory = [point.copy()]
    for iteration in range(max_iterations):
        residual = residual_function(point)
        jacobian = jacobian_function(point)
        gradient = jacobian.T @ residual
        if np.linalg.norm(gradient) <= tolerance:
            break
        direction = solve_linear_system(jacobian.T @ jacobian, -gradient)
        current_value = 0.5 * (residual @ residual)
        step_size = 1.
        for backtrack in range(40):
            with np.errstate(over="ignore", invalid="ignore"):
                candidate_residual = residual_function(point + step_size * direction)
                candidate_value = 0.5 * (candidate_residual @ candidate_residual)
            if np.isfinite(candidate_value) and candidate_value <= current_value + 1e-4 * step_size * (gradient @ direction):
                point = point + step_size * direction
                break
            step_size *= 0.5
        else:
            raise RuntimeError("Gauss–Newton line search failed.")
        trajectory.append(point.copy())
    return point, np.array(trajectory)
""",
        verification="""
initial_parameters = np.array([1., -0.2, 0.])
solution, gn_path = gauss_newton(exponential_residual, exponential_jacobian, initial_parameters)
reference = optimize.least_squares(exponential_residual, initial_parameters, jac=exponential_jacobian,
                                   xtol=1e-12, ftol=1e-12, gtol=1e-12)
np.testing.assert_allclose(solution, reference.x, atol=1e-5, rtol=1e-5)
assert np.linalg.norm(exponential_jacobian(solution).T @ exponential_residual(solution)) < 1e-6
epsilon = 1e-6
finite_jacobian = np.column_stack([(exponential_residual(initial_parameters + epsilon * direction) -
                                  exponential_residual(initial_parameters - epsilon * direction)) / (2 * epsilon)
                                 for direction in np.eye(3)])
np.testing.assert_allclose(exponential_jacobian(initial_parameters), finite_jacobian, atol=1e-8)
assert np.all(np.diff([0.5 * np.sum(exponential_residual(point) ** 2) for point in gn_path]) <= 1e-10)
print("Estimated parameters:", solution, "True parameters:", true_parameters)
print("Analytic Jacobian, stationarity, descent, and SciPy least-squares reference pass.")
""",
        visualization="""
figure, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].scatter(sample_times, measurements, s=12, label="measurements")
axes[0].plot(sample_times, exponential_residual(solution) + measurements, color="crimson", label="Gauss–Newton fit")
axes[0].set(xlabel="time", ylabel="measurement", title="Nonlinear system identification")
axes[0].legend()
axes[1].semilogy([0.5 * np.sum(exponential_residual(point) ** 2) for point in gn_path], "o-")
axes[1].set(xlabel="accepted iteration", ylabel="half squared residual", title="Linearize, solve, relinearize")
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        Range-only localization minimizes discrepancies between measured distances
        to known anchors and $\|p-a_i\|$. The derivative is $(p-a_i)^T/\|p-a_i\|$.
        Noncollinear anchors provide 2D information; do not initialize exactly at an
        anchor where the distance derivative is undefined. This is a small geometric
        estimation primitive related to SLAM, not a full SLAM system.
        """,
        application="""
anchors = np.array([[0., 0.], [3., 0.], [0., 3.], [3., 3.]])
true_position = np.array([1.1, 1.7])
observed_ranges = np.linalg.norm(true_position - anchors, axis=1) + rng.normal(scale=0.01, size=4)
def range_residual(position):
    return np.linalg.norm(position - anchors, axis=1) - observed_ranges
def range_jacobian(position):
    offsets = position - anchors
    distances = np.linalg.norm(offsets, axis=1)
    if np.any(distances < 1e-12):
        raise ValueError("The distance Jacobian is undefined at an anchor.")
    return offsets / distances[:, None]
estimated_position, localization_path = gauss_newton(range_residual, range_jacobian, [1., 1.])
localization_reference = optimize.least_squares(range_residual, [1., 1.], jac=range_jacobian, gtol=1e-12)
np.testing.assert_allclose(estimated_position, localization_reference.x, atol=1e-6)
print("Estimated position:", estimated_position, "Position error:", np.linalg.norm(estimated_position - true_position))
""",
        exercises=r"""
        1. Derive the residual-curvature term omitted by Gauss–Newton for the exponential model.
        2. Move all anchors onto a line and diagnose the unobservable direction.
        3. Replace the normal solve with QR; compare behavior on an ill-conditioned Jacobian.

        References: Nocedal and Wright, *Numerical Optimization*, nonlinear least squares;
        Barfoot, *State Estimation for Robotics*, nonlinear measurement models.
        """,
    )


def build_levenberg_marquardt():
    write_notebook(
        MODULE, "levenberg_marquardt.ipynb", "Module 03 — Levenberg–Marquardt and Adaptive Damping",
        theory=r"""
        When $J^TJ$ is singular or a Gauss–Newton step is too aggressive, solve
        $(J^TJ+\lambda D)p=-J^Tr$, where $D$ is a positive diagonal scale.
        As $\lambda\to0$, recover Gauss–Newton; for large $\lambda$,
        $p\approx-\lambda^{-1}D^{-1}J^Tr$, a scaled gradient step.
        The regularized system is invertible even if $J$ loses rank.

        Damping is chosen from model agreement, not a fixed schedule. The unregularized
        local model predicts decrease $\operatorname{pred}=-g^Tp-\tfrac12p^TJ^TJp$.
        The actual decrease is $f(x)-f(x+p)$; their ratio $\rho$ measures trust in the
        linearization. Accept only positive sufficient agreement, reduce damping for
        a good model, and increase it after rejection. Including the damping penalty
        in the measured data objective would compare different optimization problems.

        We use $D_{ii}=\max((J^TJ)_{ii},10^{-12})$ to account for parameter scale.
        The damping is a **step regularizer**, not automatically a prior on the final
        parameters. A genuinely regularized statistical model must include its prior
        residual / gradient in the objective itself. Global optimality is not guaranteed
        for nonconvex residual models.
        """,
        implementation=LINEAR_SOLVE + EXPONENTIAL_MODEL + """
def levenberg_marquardt(residual_function, jacobian_function, initial, initial_damping=1., tolerance=1e-8, max_iterations=200):
    if initial_damping <= 0 or not np.isfinite(initial_damping):
        raise ValueError("Damping must be positive and finite.")
    point = np.array(initial, dtype=float, copy=True)
    damping = float(initial_damping)
    trajectory = [point.copy()]
    damping_history = []
    for iteration in range(max_iterations):
        residual = residual_function(point)
        jacobian = jacobian_function(point)
        gradient = jacobian.T @ residual
        if np.linalg.norm(gradient) <= tolerance:
            break
        curvature = jacobian.T @ jacobian
        scaling = np.maximum(np.diag(curvature), 1e-12)
        direction = solve_linear_system(curvature + damping * np.diag(scaling), -gradient)
        predicted_decrease = -gradient @ direction - 0.5 * direction @ curvature @ direction
        with np.errstate(over="ignore", invalid="ignore"):
            candidate_residual = residual_function(point + direction)
            actual_decrease = 0.5 * (residual @ residual - candidate_residual @ candidate_residual)
        agreement = actual_decrease / predicted_decrease if predicted_decrease > 0 else -np.inf
        damping_history.append(damping)
        if np.isfinite(agreement) and agreement > 1e-4:
            point = point + direction
            trajectory.append(point.copy())
            damping *= max(1 / 3, 1 - (2 * agreement - 1) ** 3)
        else:
            damping *= 2
        damping = np.clip(damping, 1e-12, 1e12)
    return point, np.array(trajectory), np.array(damping_history)
""",
        verification="""
initial_parameters = np.array([1., -0.1, 0.])
solution, lm_path, damping_history = levenberg_marquardt(exponential_residual, exponential_jacobian, initial_parameters)
reference = optimize.least_squares(exponential_residual, initial_parameters, jac=exponential_jacobian,
                                   method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12)
np.testing.assert_allclose(solution, reference.x, atol=1e-5, rtol=1e-5)
assert np.linalg.norm(exponential_jacobian(solution).T @ exponential_residual(solution)) < 1e-6
assert np.all(np.diff([0.5 * np.sum(exponential_residual(point) ** 2) for point in lm_path]) <= 1e-10)
dependent_residual = lambda parameters: np.full(5, parameters.sum() - 2)
dependent_jacobian = lambda parameters: np.ones((5, 2))
dependent_solution, dependent_path, dependent_damping = levenberg_marquardt(dependent_residual, dependent_jacobian, [0., 0.])
np.testing.assert_allclose(dependent_solution.sum(), 2., atol=1e-8)
print("Fitted parameters:", solution, "Accepted steps:", len(lm_path) - 1)
print("Damped rank-deficient solve, monotone accepted objectives, and SciPy LM reference pass.")
""",
        visualization="""
figure, axes = plt.subplots(1, 3, figsize=(13, 3.5))
axes[0].scatter(sample_times, measurements, s=10)
axes[0].plot(sample_times, exponential_residual(solution) + measurements, color="crimson")
axes[0].set(xlabel="time", ylabel="measurement", title="Damped nonlinear fit")
axes[1].semilogy([0.5 * np.sum(exponential_residual(point) ** 2) for point in lm_path], "o-")
axes[1].set(xlabel="accepted iteration", ylabel="objective", title="Accept only useful steps")
axes[2].semilogy(damping_history, "o-")
axes[2].set(xlabel="attempt", ylabel="damping", title="Adaptive model trust")
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        Calibrate a saturating actuator response $y=a\tanh(ku)+c$ from synthetic
        command / output pairs. Its nonlinear gain and offset are plausible components
        of a controlled world model. Real calibration requires safe command envelopes,
        experimental approval, and identification of delay / hysteresis; no hardware
        is controlled by this notebook.
        """,
        application="""
commands = np.linspace(-2, 2, 80)
actuator_outputs = 2 * np.tanh(1.3 * commands) + 0.1 + rng.normal(scale=0.02, size=80)
def actuator_residual(parameters):
    amplitude, gain, offset = parameters
    return amplitude * np.tanh(gain * commands) + offset - actuator_outputs
def actuator_jacobian(parameters):
    amplitude, gain, offset = parameters
    response = np.tanh(gain * commands)
    return np.column_stack([response, amplitude * commands * (1 - response ** 2), np.ones_like(commands)])
actuator_parameters, actuator_path, actuator_damping = levenberg_marquardt(actuator_residual, actuator_jacobian, [1., 0.5, 0.])
actuator_reference = optimize.least_squares(actuator_residual, [1., 0.5, 0.], jac=actuator_jacobian, gtol=1e-12)
np.testing.assert_allclose(actuator_parameters, actuator_reference.x, atol=1e-5)
print("Actuator amplitude / gain / offset:", actuator_parameters)
print("Calibration MSE:", np.mean(actuator_residual(actuator_parameters) ** 2))
""",
        exercises=r"""
        1. Make one Jacobian column tiny. Compare identity damping to diagonal scaling.
        2. Log rejected steps and explain their actual / predicted decrease ratios.
        3. Add a Gaussian parameter prior as additional residuals; distinguish it from LM damping.

        References: Nocedal and Wright, *Numerical Optimization*, nonlinear least squares;
        Madsen, Nielsen, and Tingleff, *Methods for Non-Linear Least Squares Problems*.
        """,
    )


def build_trust_region_dogleg():
    write_notebook(
        MODULE, "trust_region_dogleg.ipynb", "Module 03 — Trust Regions and Powell's Dogleg",
        theory=r"""
        A trust region minimizes $m(p)=f(x)+g^Tp+\tfrac12p^TBp$ subject to
        $\|p\|\le\Delta$. For $B\succ0$, the Newton endpoint is $p_B=-B^{-1}g$.
        Minimizing along the negative gradient gives the Cauchy endpoint
        $p_U=-(g^Tg)/(g^TBg)\,g$.

        Powell's dogleg follows the segment from zero to $p_U$, then from $p_U$ to
        $p_B$. If $p_B$ fits, use it. If $p_U$ is outside, use the radial gradient
        boundary point. Otherwise solve $\|p_U+\tau(p_B-p_U)\|^2=\Delta^2$
        for $\tau\in[0,1]$. Expanding gives a scalar quadratic, whose positive root
        locates the sphere intersection. This is an approximation to the exact trust
        subproblem and assumes positive-definite curvature.

        Use $\rho=(f(x)-f(x+p))/(m(0)-m(p))$ to accept steps and adapt $\Delta$.
        Poor agreement shrinks the region; good agreement at the boundary permits
        expansion. Our generalized driver falls back to a gradient boundary step
        for singular / non-descent curvature; it does not solve the indefinite
        subproblem optimally or claim global optimality for nonconvex objectives.

        Unlike line search (fix direction, choose length), trust regions choose a
        direction **and** length within a model-validity neighborhood. A parameter
        trust region is not a physical obstacle-avoidance safety constraint.
        """,
        implementation=LINEAR_SOLVE + ROSENBROCK + """
def dogleg_step(gradient, curvature, radius):
    gradient_norm = np.linalg.norm(gradient)
    if gradient_norm == 0:
        return np.zeros_like(gradient)
    gradient_boundary = -radius * gradient / gradient_norm
    gradient_curvature = gradient @ curvature @ gradient
    try:
        newton_step = solve_linear_system(curvature, -gradient)
    except np.linalg.LinAlgError:
        return gradient_boundary
    if gradient_curvature <= 0 or gradient @ newton_step >= 0:
        return gradient_boundary
    if np.linalg.norm(newton_step) <= radius:
        return newton_step
    cauchy_step = -(gradient @ gradient) / gradient_curvature * gradient
    if np.linalg.norm(cauchy_step) >= radius:
        return gradient_boundary
    segment = newton_step - cauchy_step
    quadratic = segment @ segment
    linear = 2 * (cauchy_step @ segment)
    constant = cauchy_step @ cauchy_step - radius ** 2
    fraction = (-linear + np.sqrt(max(linear ** 2 - 4 * quadratic * constant, 0))) / (2 * quadratic)
    return cauchy_step + fraction * segment

def trust_region_dogleg(objective, gradient_function, hessian_function, initial, initial_radius=1., maximum_radius=10., tolerance=1e-9, max_iterations=300):
    if not 0 < initial_radius <= maximum_radius:
        raise ValueError("Require 0 < initial radius <= maximum radius.")
    point = np.array(initial, dtype=float, copy=True)
    radius = float(initial_radius)
    trajectory = [point.copy()]
    radius_history = []
    for iteration in range(max_iterations):
        gradient = gradient_function(point)
        if np.linalg.norm(gradient) <= tolerance:
            break
        curvature = hessian_function(point)
        direction = dogleg_step(gradient, curvature, radius)
        predicted_decrease = -gradient @ direction - 0.5 * direction @ curvature @ direction
        actual_decrease = objective(point) - objective(point + direction)
        agreement = actual_decrease / predicted_decrease if predicted_decrease > 0 else -np.inf
        radius_history.append(radius)
        if agreement < 0.25 or not np.isfinite(agreement):
            radius *= 0.25
        elif agreement > 0.75 and np.isclose(np.linalg.norm(direction), radius, rtol=1e-6):
            radius = min(2 * radius, maximum_radius)
        if np.isfinite(agreement) and agreement > 0.1:
            point = point + direction
            trajectory.append(point.copy())
        if radius < np.finfo(float).eps:
            raise RuntimeError("Trust region collapsed before convergence.")
    return point, np.array(trajectory), np.array(radius_history)
""",
        verification="""
probe_gradient = np.array([1., 1.])
probe_curvature = np.diag([1., 10.])
for radius in [0.01, 0.4, 10.]:
    step = dogleg_step(probe_gradient, probe_curvature, radius)
    assert np.linalg.norm(step) <= radius + 1e-12
    assert probe_gradient @ step + 0.5 * step @ probe_curvature @ step < 0
    if radius < np.linalg.norm(np.linalg.solve(probe_curvature, -probe_gradient)):
        np.testing.assert_allclose(np.linalg.norm(step), radius, atol=1e-12)
    else:
        np.testing.assert_allclose(step, np.linalg.solve(probe_curvature, -probe_gradient))
solution, dogleg_path, radius_history = trust_region_dogleg(rosenbrock, rosenbrock_gradient, rosenbrock_hessian, [-1.2, 1.])
reference = optimize.minimize(rosenbrock, [-1.2, 1.], jac=rosenbrock_gradient, method="BFGS")
np.testing.assert_allclose(solution, [1., 1.], atol=1e-7)
np.testing.assert_allclose(solution, reference.x, atol=1e-5)
assert np.linalg.norm(rosenbrock_gradient(solution)) < 1e-7
assert np.all(np.diff([rosenbrock(point) for point in dogleg_path]) <= 1e-10)
print("All three dogleg branches, radius constraints, descent, and Rosenbrock reference pass.")
""",
        visualization="""
horizontal, vertical = np.meshgrid(np.linspace(-1.6, 1.4, 200), np.linspace(-0.5, 1.8, 200))
surface = 100 * (vertical - horizontal ** 2) ** 2 + (1 - horizontal) ** 2
figure, axes = plt.subplots(1, 3, figsize=(13, 3.5))
axes[0].contour(horizontal, vertical, surface, levels=np.logspace(-1, 3, 18))
axes[0].plot(dogleg_path[:, 0], dogleg_path[:, 1], ".-", color="crimson")
axes[0].set(xlabel="parameter 1", ylabel="parameter 2", title="Trust-region trajectory")
axes[1].semilogy(np.maximum([rosenbrock(point) for point in dogleg_path], 1e-20), "o-")
axes[1].set(xlabel="accepted iteration", ylabel="objective", title="Model-agreement acceptance")
axes[2].plot(radius_history, "o-")
axes[2].set(xlabel="attempt", ylabel="radius", title="Adaptive region size")
plt.tight_layout()
plt.show()
""",
        application_text=r"""
        For a Gaussian policy with fixed covariance $\sigma^2I$, changing its mean
        from $\mu$ to $\mu+p$ gives exact $D_{KL}=\|p\|^2/(2\sigma^2)$.
        A Euclidean radius therefore bounds each update's policy KL in this special
        case. This illustrates the motivation for trust-region policy optimization;
        it is not a TRPO implementation or a bound on physical action safety.
        """,
        application="""
policy_target = np.array([1., -0.5])
policy_variance = 0.25
maximum_policy_kl = 0.045
policy_radius = np.sqrt(2 * policy_variance * maximum_policy_kl)
policy_objective = lambda mean: 0.5 * np.sum((mean - policy_target) ** 2)
policy_gradient = lambda mean: mean - policy_target
policy_solution, policy_path, policy_radii = trust_region_dogleg(policy_objective, policy_gradient, lambda mean: np.eye(2),
                                                               np.zeros(2), initial_radius=policy_radius, maximum_radius=policy_radius)
update_kl = np.sum(np.diff(policy_path, axis=0) ** 2, axis=1) / (2 * policy_variance)
assert np.all(update_kl <= maximum_policy_kl + 1e-12)
np.testing.assert_allclose(policy_solution, policy_target, atol=1e-8)
print("Maximum per-update Gaussian-policy KL:", update_kl.max(), "Allowed:", maximum_policy_kl)
""",
        exercises=r"""
        1. Derive the scalar quadratic used for the dogleg / sphere intersection.
        2. Compare line-search Newton and dogleg on the same starting points.
        3. Explain why a fixed-covariance Gaussian KL bound does not bound collision risk.

        References: Nocedal and Wright, *Numerical Optimization*, trust-region methods;
        Schulman et al., *Trust Region Policy Optimization* (2015).
        """,
    )


def build_all():
    build_gradient_descent()
    build_newton_method()
    build_gauss_newton()
    build_levenberg_marquardt()
    build_trust_region_dogleg()


if __name__ == "__main__":
    build_all()
