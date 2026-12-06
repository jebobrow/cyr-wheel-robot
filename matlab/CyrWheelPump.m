clear; clf
syms q1 q2 q1d q2d R m_w m_arm g real
% q1 is wheel angle cw from vertical, q2 is arm angle relative to wheel
q  = [q1, q2]';
qd = [q1d, q2d]';

P1 = [R*q1; 0];
%P2 = [P1(1) + R*sin(q1) + R*sin(q1+q2+pi); R*cos(q1) + R*cos(q1+q2+pi)];
P2 = [P1(1) + R*cos(q1) + R*cos(q1+q2+pi); -R*sin(q1) - R*sin(q1+q2+pi)];

V1 = jacobian(P1,q)*qd;
V2 = jacobian(P2,q)*qd;
V1sq = V1'*V1;
V2sq = V2'*V2;

% Kinetic and potential energies
KE = (1/2)*(m_w*V1sq + m_arm*V2sq + m_w*R^2*(q1d)^2 );
PE = m_arm*g*P2(2);

Mqd = jacobian(KE,qd);
M = simplify( jacobian(Mqd ,qd ) );
Mdqd = simplify( jacobian(Mqd,q)*qd );
dTdq = simplify(jacobian(KE,q)');
dVdq = simplify(jacobian(PE,q)');

%% ===== SIMULATION SCRIPT =====
%  Append after the symbolic derivation above.
%
%  Equations of motion:  M*qdd + c(q,qd) + g(q) = Q
%    c = Mdqd - dTdq    (Coriolis / centrifugal)
%    g = dVdq            (gravity)
%    Q = [0; tau]        (torque between wheel & arm → acts on q2)

%% 1) Convert symbolic → fast numeric functions
C_sym = Mdqd - dTdq;                         % Coriolis + centrifugal

vars  = {q1, q2, q1d, q2d, R, m_w, m_arm, g};
M_fn  = matlabFunction(M,     'Vars', vars);
C_fn  = matlabFunction(C_sym, 'Vars', vars);
G_fn  = matlabFunction(dVdq,  'Vars', vars);

%% 2) Parameters
par.R     = 0.1;       % wheel radius               [m]
par.m_w   = 0.2;       % wheel mass                 [kg]
par.m_arm = 0.1;       % arm mass                   [kg]
par.g     = 9.81;      % gravity                    [m/s^2]

%% 3) PD Controller
par.q2_des = 0.0;      % desired arm angle relative to wheel  [rad]
par.Kp     = 10.0;     % proportional gain                    [N·m/rad]
par.Kd     = 1;      % derivative  gain                     [N·m·s/rad]
Amp = 5*pi/180;

par.tauFcn = @(t,x) -par.Kp * (x(2) - Amp*sin(x(1) + 1.3*pi/4)) ...
                     -par.Kd *  x(4);


%% 4) Initial conditions  [q1, q2, q1dot, q2dot]
x0 = [ 0.0;    % q1  – wheel angle from vertical    [rad]
        0.0;    % q2  – arm angle relative to wheel  [rad]
        10;    % q1d                                [rad/s]
        0.0];   % q2d                                [rad/s]

%% 5) Integrate
tspan = [0 2];
opts  = odeset('RelTol',1e-8,'AbsTol',1e-10);

[t, X] = ode45(@(t,x) eomFcn(t,x,par,M_fn,C_fn,G_fn), tspan, x0, opts);

%% 6) Plot results
figure('Name','Simulation Results');

subplot(2,1,1);
plot(t, X(:,1), 'b', t, X(:,2), 'r', 'LineWidth', 1.5);
xlabel('Time [s]'); ylabel('Angle [rad]');
legend('q_1 (wheel)','q_2 (arm, rel)','Location','best');
title('Joint Angles'); grid on;

subplot(2,1,2);
plot(t, X(:,3), 'b', t, X(:,4), 'r', 'LineWidth', 1.5);
xlabel('Time [s]'); ylabel('Angular rate [rad/s]');
legend('$\dot{q}_1$','$\dot{q}_2$','Interpreter','latex','Location','best');
title('Joint Rates'); grid on;

%% Energy & Power diagnostics
KE_vals = zeros(size(t));
PE_vals = zeros(size(t));
Pmotor  = zeros(size(t));
Tau  = zeros(size(t));
Q1  = zeros(size(t));
Q2 = zeros(size(t));
Q2d  = zeros(size(t));

for i = 1:length(t)
    xi  = X(i,:)';
    q1i = xi(1); q2i = xi(2); q1di = xi(3); q2di = xi(4);
    
    args = {q1i, q2i, q1di, q2di, par.R, par.m_w, par.m_arm, par.g};
    Mi = M_fn(args{:});
    qdi = [q1di; q2di];
    
    KE_vals(i) = 0.5 * qdi' * Mi * qdi;
    
    P2y = par.R*cos(q1i) + par.R*cos(q1i + q2i + pi);
    PE_vals(i) = par.m_arm * par.g * P2y;
    
    tau_i = par.tauFcn(t(i), xi);

    Tau(i) = tau_i;
    Q1(i) = mod(q1i,(2*pi))*180/pi;
    Q2(i) = q2i*180/pi;
    Q2d(i) = q2di;

    Pmotor(i) = tau_i * q2di;
end

E_total = KE_vals + PE_vals;

figure('Name','Energy Analysis');

subplot(3,1,1);
plot(t, KE_vals, 'b', t, PE_vals, 'r', t, E_total, 'k', 'LineWidth', 1.5);
xlabel('Time [s]'); ylabel('Energy [J]');
legend('KE','PE','Total','Location','best');
title('Energy vs Time — watch total energy grow'); grid on;

subplot(3,1,2);
plot(t, Pmotor, 'LineWidth', 1);
xlabel('Time [s]'); ylabel('Power [W]');
title('Motor power  $\tau\dot{q}_2$  (positive = energy in)', 'Interpreter', 'latex'); grid on;

subplot(3,1,3);
E_motor_cum = cumtrapz(t, Pmotor);
plot(t, E_total - E_total(1), 'k', t, E_motor_cum, 'm--', 'LineWidth', 1.5);
xlabel('Time [s]'); ylabel('Energy [J]');
legend('\Delta E_{total}', '\int P_{motor} dt', 'Location','best');
title('Cumulative motor work = change in total energy'); grid on;

%%
figure('Name','shit');

%subplot(2,1,1);
Tau(1:400)=0;
Pmotor(1:400)=0;
plot(t, Tau*50, 'b', t, Q1/100, 'g', t, Pmotor*100, 'r',t, Q2d, 'k', 'LineWidth', 1.5);
legend('Tau', 'mod(q1,2*pi)','Power','q2dot');
title('Joint rates and torque'); grid on;

%% 7) Animation
%%{
figure('Name','Wheel-Arm Animation');
tic;
k = 1;
while k <= length(t)
    % Find the frame whose sim-time matches elapsed wall-clock time
    k = find(t >= toc/10, 1, 'first');
    if isempty(k), break; end

    cla; hold on; axis equal; grid on;

    q1k = X(k,1);  q2k = 5*X(k,2);  Rv = par.R;
    Pw  = [Rv*q1k; 0];
    Pj  = Pw + Rv*[sin(q1k); cos(q1k)];
    Pa  = Pj + Rv*[sin(q1k+q2k+pi); cos(q1k+q2k+pi)];

    plot([Pw(1)-4*Rv, Pw(1)+4*Rv], -Rv*[1 1], 'k', 'LineWidth', 2);
    th = linspace(0,2*pi,60);
    plot(Pw(1)+Rv*cos(th), Pw(2)+Rv*sin(th), 'b', 'LineWidth',1.5);
    plot(Pw(1), Pw(2), 'b.', 'MarkerSize',14);
    plot([Pw(1) Pj(1)], [Pw(2) Pj(2)], 'b', 'LineWidth',1);
    plot([Pj(1) Pa(1)], [Pj(2) Pa(2)], 'r-o', 'LineWidth',2, ...
         'MarkerFaceColor','r','MarkerSize',6);

    xlim(Pw(1)+4*Rv*[-1 1]);
    ylim([-2*Rv, 3*Rv]);
    title(sprintf('t = %.2f s', t(k)));
    drawnow;
end
%%}
%% ===== Equations of motion (local function) =====
function dx = eomFcn(t, x, p, M_fn, C_fn, G_fn)
    q1v  = x(1);  q2v  = x(2);
    q1dv = x(3);  q2dv = x(4);

    args = {q1v, q2v, q1dv, q2dv, p.R, p.m_w, p.m_arm, p.g};

    Mv = M_fn(args{:});
    Cv = C_fn(args{:});
    Gv = G_fn(args{:});

    % Generalised forces
    if isfield(p, 'tauFcn')
        tau = p.tauFcn(t, x);       % ← now passes state
    else
        tau = p.tau;
    end
    Q = [0; tau];

    % M*qdd = Q - C - G
    qdd = Mv \ (Q - Cv - Gv);

    dx = [q1dv; q2dv; qdd(1); qdd(2)];
end