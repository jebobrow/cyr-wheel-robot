clear;
close all
%% ============================================================
%% rolling_hoop_sim.m — Simulation + Animation in one file
%% ============================================================

%% Parameters
params = [1.0;    % m   — hoop mass (kg)
          0.3;    % mi  — internal mass (kg)
          0.5;    % Rr  — hoop radius (m)
          9.81];  % g   — gravity (m/s^2)

Rr_val = params(3);

%% Initial conditions — consistent with rolling constraint
q0  = [0; 0; Rr_val; 0; 0; 0; pi/4];
dq_dummy = zeros(7,1);
[~, ~, Ac0, ~] = dynamics_func(q0, dq_dummy, 0, ...
    params(1), params(2), params(3), params(4));
N = null(Ac0);
dq_desired = zeros(7,1);
dq_desired(2) = 15.0;           % roll forward in y
dq0 = N * (N \ dq_desired);    % project to consistent subspace
state0 = [q0; dq0];

%% ============================================================
%% 1) Integrate FIRST
%% ============================================================
opts = odeset('RelTol',1e-8, 'AbsTol',1e-10);
[t, S] = ode45(@(t,s) hoop_ode(t, s, params), [0 15], state0, opts);

%% ============================================================
%% 2) Animate AFTER simulation results exist
%% ============================================================

% Hoop circle in body frame (y-z plane, since x = axle)
N_pts = 60;
s = linspace(0, 2*pi, N_pts);
hoop_body = [zeros(1,N_pts); Rr_val*cos(s); Rr_val*sin(s)];

% Downsample for smooth animation
fps = 30;
t_anim = linspace(t(1), t(end), fps * (t(end)-t(1)));
S_anim = interp1(t, S, t_anim);

% Set up figure
fig = figure('Color','w','Position',[100 100 900 700]);
ax  = axes('Parent',fig);
hold(ax,'on'); grid(ax,'on'); axis(ax,'equal');
xlabel(ax,'X'); ylabel(ax,'Y'); zlabel(ax,'Z');
view(ax, 30, 25);

% Determine axis limits from trajectory
x_all = S(:,1); y_all = S(:,2);
pad = 2*Rr_val;
xlim(ax, [min(x_all)-pad, max(x_all)+pad]);
ylim(ax, [min(y_all)-pad, max(y_all)+pad]);
zlim(ax, [-0.1, 3*Rr_val]);

% Draw ground plane
gx = xlim(ax); gy = ylim(ax);
patch(ax, [gx(1) gx(2) gx(2) gx(1)], ...
          [gy(1) gy(1) gy(2) gy(2)], ...
          [0 0 0 0], [0.9 0.9 0.9], ...
          'FaceAlpha', 0.5, 'EdgeColor', 'none');

% Initialize plot objects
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

%% Animation loop
trail_x = []; trail_y = []; trail_z = [];

for k = 1:length(t_anim)
    qk = S_anim(k, 1:7)';

    xk     = qk(1); yk = qk(2); zk = qk(3);
    phik   = qk(4); thetak = qk(5); psik = qk(6);
    alphak = qk(7);

    % Rotation matrix R = Rz*Ry*Rx
    Rx = [1 0 0; 0 cos(phik) -sin(phik); 0 sin(phik) cos(phik)];
    Ry = [cos(thetak) 0 sin(thetak); 0 1 0; -sin(thetak) 0 cos(thetak)];
    Rz = [cos(psik) -sin(psik) 0; sin(psik) cos(psik) 0; 0 0 1];
    R  = Rz * Ry * Rx;

    % Hoop in world frame
    center = [xk; yk; zk];
    hoop_world = R * hoop_body + center;

    % Axle endpoints (short line along body x)
    axle_len = 0.3 * Rr_val;
    axle_world = R * [[-axle_len; 0; 0], [axle_len; 0; 0]] + center;

    % Internal mass in world frame
    pos_i_body = [Rr_val*sin(alphak); Rr_val*(1-cos(alphak)); 0];
    pos_i_world = center + R * pos_i_body;

    % Contact point
    ez = [0;0;1];
    ex_w = R(:,1);
    d_vec = ez - (ez'*ex_w)*ex_w;
    d_hat = d_vec / norm(d_vec);
    r_contact = center - Rr_val * d_hat;

    % Trail
    trail_x(end+1) = xk;
    trail_y(end+1) = yk;
    trail_z(end+1) = zk;

    % Update plot objects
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
    speed = 1;           % 1 means real time 1/4 means quarter speed
    pause(1/(fps * speed));
end

%% ============================================================
%% 3) Local function MUST be at the very end of the script
%% ============================================================
function dstate = hoop_ode(t, state, params)
    q  = state(1:7);
    dq = state(8:14);

    m_val  = params(1);
    mi_val = params(2);
    Rr_val = params(3);
    g_val  = params(4);

    % PD control on alpha
    alpha_des = deg2rad(20);
    Kp = 100.0;  Kd = 10.0;
    tau = -Kp*(q(7)-alpha_des) - Kd*dq(7);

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