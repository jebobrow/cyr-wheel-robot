%% Symbolic Cyr Wheel Inertia Tensor
%  Two bodies: hoop (thin ring) + rider (point mass)
%  J1 = 0, J2 = theta (symbolic)
%  Compute combined CM, then total inertia about that CM

clear; clc;
syms theta real

%% Parameters
R = sym(0.095);         % wheel radius (m)
B = sym(0.030);         % bracket length (m)
L = sym(0.080);         % arm length (m)
M = sym(0.200);         % hoop mass (kg)
m = sym(0.100);         % rider mass (kg)
d = R - B;              % J2 pivot radial distance from center = 0.065 m

%% ---- Body 1: Hoop ----
% CM at origin, diagonal inertia (thin ring in XY plane, spin axis = Z)
r1 = [0; 0; 0];
I1 = diag([M*R^2/2, M*R^2/2, M*R^2]);

%% ---- Body 2: Rider (point mass) ----
% J2 rotates around Y by theta
% Rider sits at local (-L, 0, 0) from J2 pivot at (d, 0, 0)
% After R_y(theta): rider position in hoop frame
r2 = [d - L*cos(theta);
      0;
      L*sin(theta)];

% Point mass: inertia about own CM = 0
I2 = sym(zeros(3));

%% ---- Combined center of mass ----
M_tot = M + m;
r_cm = (M*r1 + m*r2) / M_tot;
r_cm = simplify(r_cm);

fprintf('=== Combined CM position ===\n');
pretty(r_cm)

%% ---- Parallel axis theorem ----
%  Transfer each body's inertia from its own CM to the combined CM
%  I_new = I_own + mass * ( (v'*v)*eye(3) - v*v' )
%  where v = vector from new origin (combined CM) to body's own CM

steiner = @(mass, v) mass * (v.'*v * eye(3) - v*v.');

v1 = r1 - r_cm;        % combined CM -> hoop CM
v2 = r2 - r_cm;        % combined CM -> rider CM

I_total = (I1 + steiner(M, v1)) + (I2 + steiner(m, v2));
I_total = simplify(I_total);

%% ---- Display symbolic results ----
fprintf('\n=== Combined inertia tensor about combined CM ===\n');
fprintf('\nI_xx(theta) = '); pretty(simplify(I_total(1,1)))
fprintf('\nI_yy(theta) = '); pretty(simplify(I_total(2,2)))
fprintf('\nI_zz(theta) = '); pretty(simplify(I_total(3,3)))
fprintf('\nI_xz(theta) = '); pretty(simplify(I_total(1,3)))
fprintf('\nI_xy(theta) = '); pretty(simplify(I_total(1,2)))
fprintf('\nI_yz(theta) = '); pretty(simplify(I_total(2,3)))

%% ---- Numerical check at theta = 10 deg ----
theta_test = deg2rad(10);

fprintf('\n=== Numerical evaluation at theta = 10 deg ===\n');
r_cm_num = double(subs(r_cm, theta, theta_test));
fprintf('Combined CM = [%.6f, %.6f, %.6f] m\n', r_cm_num);

I_num = double(subs(I_total, theta, theta_test));
fprintf('\nI_total (kg·m²):\n');
fprintf('  [%+.6e  %+.6e  %+.6e]\n', I_num(1,:));
fprintf('  [%+.6e  %+.6e  %+.6e]\n', I_num(2,:));
fprintf('  [%+.6e  %+.6e  %+.6e]\n', I_num(3,:));

%% ---- Numerical check at theta = 0 deg (sanity) ----
fprintf('\n=== Sanity check at theta = 0 deg ===\n');
r_cm_0 = double(subs(r_cm, theta, 0));
fprintf('Combined CM = [%.6f, %.6f, %.6f] m\n', r_cm_0);
fprintf('  (Rider at x = %.4f, so CM should shift negative-x)\n', ...
    double(d - L));

I_num_0 = double(subs(I_total, theta, 0));
fprintf('\nI_total (kg·m²):\n');
fprintf('  [%+.6e  %+.6e  %+.6e]\n', I_num_0(1,:));
fprintf('  [%+.6e  %+.6e  %+.6e]\n', I_num_0(2,:));
fprintf('  [%+.6e  %+.6e  %+.6e]\n', I_num_0(3,:));
fprintf('  (At theta=0: rider in XY plane, so I_xz should = 0)\n');

%% ---- Plot components vs theta ----
theta_vec = linspace(0, deg2rad(25), 200);

I_xx_vec = double(subs(I_total(1,1), theta, theta_vec));
I_yy_vec = double(subs(I_total(2,2), theta, theta_vec));
I_zz_vec = double(subs(I_total(3,3), theta, theta_vec));
I_xz_vec = double(subs(I_total(1,3), theta, theta_vec));

figure('Position', [100 100 900 600]);
subplot(2,1,1)
plot(rad2deg(theta_vec), I_xx_vec*1e6, 'r-', 'LineWidth', 1.5); hold on
plot(rad2deg(theta_vec), I_yy_vec*1e6, 'g-', 'LineWidth', 1.5);
plot(rad2deg(theta_vec), I_zz_vec*1e6, 'b-', 'LineWidth', 1.5);
xlabel('\theta (deg)'); ylabel('I (×10^{-6} kg·m²)');
title('Diagonal moments of inertia vs J2 angle');
legend('I_{xx}', 'I_{yy}', 'I_{zz}', 'Location', 'best');
grid on

subplot(2,1,2)
plot(rad2deg(theta_vec), I_xz_vec*1e6, 'k-', 'LineWidth', 1.5);
xlabel('\theta (deg)'); ylabel('I_{xz} (×10^{-6} kg·m²)');
title('Product of inertia I_{xz} vs J2 angle');
yline(0, '--', 'Color', [0.5 0.5 0.5]);
grid on

sgtitle('Combined (Hoop + Rider) Inertia Tensor about Combined CM');