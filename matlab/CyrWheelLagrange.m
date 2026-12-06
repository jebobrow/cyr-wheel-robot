%% ============================================================
%% Rolling hoop with internal rim mass — symbolic derivation
%% Body x-axis = axle (symmetry axis)
%% ============================================================
clear; clc;

syms x y z phi theta psi alpha real
syms dx dy dz dphi dtheta dpsi dalpha real
syms ddx ddy ddz ddphi ddtheta ddpsi ddalpha real
syms tau_alpha real
syms m mi Rr g real

q   = [x; y; z; phi; theta; psi; alpha];
dq  = [dx; dy; dz; dphi; dtheta; dpsi; dalpha];
ddq = [ddx; ddy; ddz; ddphi; ddtheta; ddpsi; ddalpha];

%% Rotation matrices (ZYX Euler: R = Rz*Ry*Rx)
Rx = [1 0 0; 0 cos(phi) -sin(phi); 0 sin(phi) cos(phi)];
Ry = [cos(theta) 0 sin(theta); 0 1 0; -sin(theta) 0 cos(theta)];
Rz = [cos(psi) -sin(psi) 0; sin(psi) cos(psi) 0; 0 0 1];
R  = Rz * Ry * Rx;

%% Angular velocity (body frame, ZYX convention)
W = [1  0         -sin(theta);
     0  cos(phi)   cos(theta)*sin(phi);
     0 -sin(phi)   cos(theta)*cos(phi)];
omega_body = W * dq(4:6);
omega_world = R * omega_body;

%% Hoop inertia (body frame) — x is the axle (symmetry axis)
I_hoop = diag([m*Rr^2, 0.5*m*Rr^2, 0.5*m*Rr^2]);

%% Internal mass on the rim (body frame, in the y-z hoop plane)
%  alpha=0 -> bottom of hoop [0; 0; -Rr]
%  alpha=pi -> top of hoop   [0; 0;  Rr]
pos_i = [Rr*sin(alpha); Rr*(1-cos(alpha)); 0];
dpos_i_dalpha = diff(pos_i, alpha);

%% World-frame positions
r_hoop = q(1:3);
r_mass = r_hoop + R * pos_i;

%% Internal mass velocity (transport theorem)
r_mass_dot = dq(1:3) ...
           + R * dpos_i_dalpha * dalpha ...
           + cross(omega_world, R * pos_i);

%% Kinetic and potential energy
T = 0.5*m*(dq(1:3).'*dq(1:3)) ...
  + 0.5*omega_body.'*I_hoop*omega_body ...
  + 0.5*mi*(r_mass_dot.'*r_mass_dot);

V = m*g*z + mi*g*r_mass(3);

L = T - V;

%% Euler–Lagrange equations
dLd_dq = jacobian(L, dq).';
dLd_q  = jacobian(L, q).';
ddt_dLd_dq = jacobian(dLd_dq, q)*dq + jacobian(dLd_dq, dq)*ddq;

Q_ext = [0; 0; 0; 0; 0; 0; tau_alpha];

EOM = ddt_dLd_dq - dLd_q - Q_ext;    % = A_c' * lambda

%% Extract mass matrix M and remainder h
%  EOM = M*ddq + h, so: M*ddq + h = A_c'*lambda
M = jacobian(EOM, ddq);               % 7x7
h = simplify(EOM - M*ddq);            % 7x1 (Coriolis + gravity + ...)

%% ===== Rolling constraint (your original formulation) =====
ez = [0; 0; 1];
ex_body  = [1; 0; 0];
ex_world = R * ex_body;

d_vec     = ez - (ez.'*ex_world)*ex_world;
d_hat     = d_vec / sqrt(d_vec.'*d_vec);
r_contact = -Rr * d_hat;

vc  = dq(1:3) + cross(omega_world, r_contact);   % contact velocity
A_c = jacobian(vc, dq);                           % 3x7

%% Acceleration-level constraint: A_c*ddq + (dA_c/dt)*dq = 0
Adot_dq = jacobian(A_c*dq, q) * dq;               % 3x1

%% Generate compiled function
fprintf('Generating dynamics_func.m (this may take several minutes)...\n');

matlabFunction(M, h, A_c, Adot_dq, ...
    'File', 'dynamics_func', ...
    'Vars', {q, dq, tau_alpha, m, mi, Rr, g}, ...
    'Outputs', {'M_out','h_out','Ac_out','Adot_dq_out'});

fprintf('Done.\n');