clear;
close all;
%% ============================================================
%% rolling_hoop_sim.m — Simulation + Animation in one file
%% ============================================================

%% Parameters
params = [1.0;    % m   — hoop mass (kg)
          0.3;    % mi  — internal mass (kg)
          0.5;    % Rr  — hoop radius (m)
          9.81];  % g   — gravity (m/s^2)

Rr_val = params(3);

%% Controller gains
Kp = 100;
Kd = 10;

%% ============================================================
%% Steady-State Sweep: for each alpha, find (theta, tau)
%% ============================================================
v_ss = 6.5;          % forward speed  (m/s)
Rp   = 10;          % desired path radius (m)

theta_max = deg2rad(30);
alpha_max = deg2rad(45);

alpha_vec = linspace(-alpha_max, alpha_max, 201);
theta_vec = NaN(size(alpha_vec));
tau_vec   = NaN(size(alpha_vec));

fsolve_opts = optimoptions('fsolve','Display','none', ...
                           'TolFun',1e-12,'TolX',1e-12);
theta_guess = atan2(v_ss^2, params(4)*Rp);
theta_guess = max(-theta_max, min(theta_max, theta_guess));

for k = 1:numel(alpha_vec)
    [sol, ~, flag] = fsolve(@(th) ss_residual_tau(th, alpha_vec(k), ...
                              v_ss, Rp, params), theta_guess, fsolve_opts);

    if flag > 0 && abs(sol) <= theta_max
        theta_vec(k) = sol;
        [~, tau_vec(k)] = ss_residual_tau(sol, alpha_vec(k), v_ss, Rp, params);
        theta_guess = sol;
    end
end

%% ---- Check if ANY valid solutions exist ----
valid = ~isnan(theta_vec);
if ~any(valid)
    warning(['No steady-state solution found within bounds ' ...
             '(|theta|<=30deg, |alpha|<=45deg). Skipping simulation.']);
    return;
end

%% ---- Plot the family of solutions ----
figure;
subplot(2,1,1);
plot(rad2deg(alpha_vec(valid)), rad2deg(theta_vec(valid)), 'LineWidth', 1.5);
xlabel('\alpha  (deg)'); ylabel('\theta  (deg)');
title(sprintf('Steady-state lean  (v = %.1f m/s,  R_p = %.1f m)', v_ss, Rp));
yline([-30 30],'r--',{'-30°','+30°'});
grid on;

subplot(2,1,2);
plot(rad2deg(alpha_vec(valid)), tau_vec(valid), 'LineWidth', 1.5);
yline(0,'--');
xlabel('\alpha  (deg)'); ylabel('\tau  (N\cdotm)');
title('Required holding torque');
grid on;

%% ---- Find the zero-torque equilibrium within the valid set ----
[~, idx0] = min(abs(tau_vec(valid)));
valid_idx = find(valid);
idx0 = valid_idx(idx0);

fprintf('\nZero-torque equilibrium:\n');
fprintf('  alpha = %.4f rad  (%.2f°)\n', alpha_vec(idx0), rad2deg(alpha_vec(idx0)));
fprintf('  theta = %.4f rad  (%.2f°)\n', theta_vec(idx0), rad2deg(theta_vec(idx0)));
fprintf('  tau   = %.4e N·m\n\n', tau_vec(idx0));

%% ---- Pick a specific alpha and build ICs ----
alpha_des = alpha_vec(idx0);
theta_ss  = theta_vec(idx0);
tau_ff    = tau_vec(idx0);

fprintf('Using alpha_des = %.4f rad  ->  theta = %.4f rad,  tau_ff = %.4f N·m\n', ...
        alpha_des, theta_ss, tau_ff);

q0  = [0; 0; Rr_val*cos(theta_ss); 0; theta_ss; 0; alpha_des];
[~, ~, ~, dq0] = ss_residual_tau(theta_ss, alpha_des, v_ss, Rp, params);
state0 = [q0; dq0];

%% ============================================================
%% 1) Integrate
%% ============================================================
ode_opts = odeset('RelTol',1e-8, 'AbsTol',1e-10);
[t, S] = ode45(@(t,st) hoop_ode(t, st, params, Kp, Kd, alpha_des, tau_ff), ...
               [0 30], state0, ode_opts);

%% ============================================================
%% 2) Animate
%% ============================================================

N_pts = 60;
s_ang = linspace(0, 2*pi, N_pts);
hoop_body = [zeros(1,N_pts); Rr_val*cos(s_ang); Rr_val*sin(s_ang)];

fps   = 30;
speed = 5;
t_anim = linspace(t(1), t(end), fps * (t(end)-t(1)));
S_anim = interp1(t, S, t_anim);

fig = figure('Color','w','Position',[100 100 900 700]);
ax  = axes('Parent',fig);
hold(ax,'on'); grid(ax,'on'); axis(ax,'equal');
xlabel(ax,'X'); ylabel(ax,'Y'); zlabel(ax,'Z');
view(ax, 30, 25);

x_all = S(:,1); y_all = S(:,2);
pad = 2*Rr_val;
xlim(ax, [min(x_all)-pad, max(x_all)+pad]);
ylim(ax, [min(y_all)-pad, max(y_all)+pad]);
zlim(ax, [-0.1, 3*Rr_val]);

gx = xlim(ax); gy = ylim(ax);
patch(ax, [gx(1) gx(2) gx(2) gx(1)], ...
          [gy(1) gy(1) gy(2) gy(2)], ...
          [0 0 0 0], [0.9 0.9 0.9], ...
          'FaceAlpha', 0.5, 'EdgeColor', 'none');

h_hoop    = plot3(ax, nan, nan, nan, 'b-', 'LineWidth', 2);
h_axle    = plot3(ax, nan, nan, nan, 'b-', 'LineWidth', 1);
h_center  = plot3(ax, nan, nan, nan, 'bo', 'MarkerSize', 6, ...
                  'MarkerFaceColor', 'b');
h_mass    = plot3(ax, nan, nan, nan, 'ro', 'MarkerSize', 10, ...
                  'MarkerFaceColor', 'r');
h_contact = plot3(ax, nan, nan, nan, 'kx', 'MarkerSize', 10, ...
                  'LineWidth', 2);
h_trail   = plot3(ax, nan, nan, nan, 'b--', 'LineWidth', 0.5);
h_time    = title(ax, 't = 0.000 s');

legend(ax, [h_hoop, h_mass, h_contact], ...
       {'Hoop','Internal mass','Contact point'}, ...
       'Location','northeast');

trail_x = []; trail_y = []; trail_z = [];

for k = 1:length(t_anim)
    qk = S_anim(k, 1:7)';

    xk     = qk(1); yk = qk(2); zk = qk(3);
    phik   = qk(4); thetak = qk(5); psik = qk(6);
    alphak = qk(7);

    Rx = [1 0 0; 0 cos(phik) -sin(phik); 0 sin(phik) cos(phik)];
    Ry = [cos(thetak) 0 sin(thetak); 0 1 0; -sin(thetak) 0 cos(thetak)];
    Rz = [cos(psik) -sin(psik) 0; sin(psik) cos(psik) 0; 0 0 1];
    R  = Rz * Ry * Rx;

    center     = [xk; yk; zk];
    hoop_world = R * hoop_body + center;

    axle_len   = 0.3 * Rr_val;
    axle_world = R * [[-axle_len; 0; 0], [axle_len; 0; 0]] + center;

    pos_i_body  = [Rr_val*sin(alphak); Rr_val*(1-cos(alphak)); 0];
    pos_i_world = center + R * pos_i_body;

    ez    = [0;0;1];
    ex_w  = R(:,1);
    d_vec = ez - (ez'*ex_w)*ex_w;
    d_hat = d_vec / norm(d_vec);
    r_contact = center - Rr_val * d_hat;

    trail_x(end+1) = xk;
    trail_y(end+1) = yk;
    trail_z(end+1) = zk;

    set(h_hoop,    'XData', hoop_world(1,:), ...
                   'YData', hoop_world(2,:), ...
                   'ZData', hoop_world(3,:));
    set(h_axle,    'XData', axle_world(1,:), ...
                   'YData', axle_world(2,:), ...
                   'ZData', axle_world(3,:));
    set(h_center,  'XData', xk, 'YData', yk, 'ZData', zk);
    set(h_mass,    'XData', pos_i_world(1), ...
                   'YData', pos_i_world(2), ...
                   'ZData', pos_i_world(3));
    set(h_contact, 'XData', r_contact(1), ...
                   'YData', r_contact(2), ...
                   'ZData', r_contact(3));
    set(h_trail,   'XData', trail_x, ...
                   'YData', trail_y, ...
                   'ZData', trail_z);
    set(h_time,    'String', sprintf('t = %.3f s', t_anim(k)));

    drawnow limitrate;
    pause(1/(fps * speed));
end

%% ============================================================
%% Local functions — MUST be at the very end
%% ============================================================
function dstate = hoop_ode(t, state, params, Kp, Kd, alpha_des, tau_ff)
    q  = state(1:7);
    dq = state(8:14);

    m_val  = params(1);
    mi_val = params(2);
    Rr_val = params(3);
    g_val  = params(4);

    % PD + feedforward control on alpha
    tau = -Kp*(q(7) - alpha_des) - Kd*dq(7) + tau_ff;

    [M_val, h_val, Ac_val, Adot_dq_val] = ...
        dynamics_func(q, dq, tau, m_val, mi_val, Rr_val, g_val);

    n  = 7;
    nc = size(Ac_val, 1);

    % Baumgarte stabilization
    alpha_b = 50;
    vel_error = Ac_val * dq;

    KKT = [ M_val,        -Ac_val';
            Ac_val,   zeros(nc,nc)];

    rhs = [-h_val; -Adot_dq_val - alpha_b * vel_error];

    sol = KKT \ rhs;
    ddq = sol(1:n);

    dstate = [dq; ddq];
end

function [res, tau_ss, ddq, dq] = ss_residual_tau(theta, alpha, v, Rp, params)
    m_val  = params(1);
    mi_val = params(2);
    Rr_val = params(3);
    g_val  = params(4);

    q = [0; 0; Rr_val*cos(theta); 0; theta; 0; alpha];

    dpsi = v / Rp;

    dq_tmp = zeros(7,1);
    [~, ~, Ac, ~] = dynamics_func(q, dq_tmp, 0, m_val, mi_val, Rr_val, g_val);

    Ac_f = Ac(:, [1 2 3 4]);
    Ac_x = Ac(:, [5 6 7]);
    dq_x = [0; dpsi; 0];

    rhs_c  = -Ac_x * dq_x;
    dq_f_p = Ac_f \ rhs_c;
    N      = null(Ac_f);
    dq_f   = dq_f_p + ((v - dq_f_p(2)) / N(2)) * N;

    dq = [dq_f; 0; dpsi; 0];

    [M, h0, Ac, Adot_dq] = dynamics_func(q, dq, 0, m_val, mi_val, Rr_val, g_val);
    nc   = size(Ac, 1);
    KKT  = [M, -Ac'; Ac, zeros(nc)];
    sol0 = KKT \ [-h0; -Adot_dq];
    ddq0 = sol0(1:7);

    [~, h1, ~, ~] = dynamics_func(q, dq, 1, m_val, mi_val, Rr_val, g_val);
    sol1    = KKT \ [-h1; -Adot_dq];
    ddq_tau = sol1(1:7) - ddq0;

    tau_ss = -ddq0(7) / ddq_tau(7);

    ddq = ddq0 + tau_ss * ddq_tau;

    res = ddq(5);
end