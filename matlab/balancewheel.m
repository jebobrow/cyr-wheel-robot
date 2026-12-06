mwheel=200;
mrider=150;
arm=8;
bracket=3;
R=(7.5*2.54)/2; %radius in cm
mservo=15;
% Assume the counter weight is on the +x side of rim
% want mrider*(R-arm-bracket) + mservo*(R-bracket) + mcounterw*R = 0
mcounterw = -1/R*(mrider*(R-arm-bracket) + mservo*(R-bracket))