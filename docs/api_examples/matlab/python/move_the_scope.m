% Move the stage, the focus and the turret, and read where they are.
%
% It moves what your scope has: the stage to a well and by a distance, the
% focus by a distance and back, the turret to a slot. Look at the sample and
% the objective first: a real scope really moves. It lights nothing and
% changes none of LumaViewPro's saved settings.
%
% Every move here waits until the scope is there. A move past the end of its
% travel is refused, and nothing moves.
%
% It leaves in the workspace: position, a struct with where the scope ended,
% x_mm and y_mm on the plate (from its left and top edges) and the focus
% z_um; an axis your scope has not is left out.
%
% It prints, on the simulated scope, once connected:
%
%   At well B2: X 23.38, Y 20.24 mm on the plate
%   Stage moved 200 um: X 23.18, Y 20.24 mm on the plate
%   Focus: Z 5000 um
%   Focus up 50 um: Z 5050 um
%   Focus back: Z 5000 um
%   Turret: slot 2

which_scope = 'simulate';   % 'scope' for the microscope itself
well = 'B2';                % a capital letter and a number, on the plate LumaViewPro is set to
step_x_um = 200;            % the stage's own direction: up on X goes toward the plate's left edge
step_y_um = 0;
step_z_um = 50;             % up; negative goes down
turret_slot = int32(2);     % a slot is a whole number, which MATLAB sends only as int32

session = lvpy.connect(which_scope);
motion = session.scope.motion;
has = session.scope.capabilities;
position = struct();

if has.has_xy_stage
    motion.move_to_well(well);
    at = session.plate_position;
    fprintf('At well %s: X %.2f, Y %.2f mm on the plate\n', well, at.x_mm, at.y_mm);
    motion.move_xy_by(step_x_um, step_y_um);
    at = session.plate_position;
    position.x_mm = at.x_mm;
    position.y_mm = at.y_mm;
    fprintf('Stage moved %g um: X %.2f, Y %.2f mm on the plate\n', ...
        hypot(step_x_um, step_y_um), position.x_mm, position.y_mm);
end

if has.has_focus
    at = session.plate_position;
    fprintf('Focus: Z %.0f um\n', at.z_um);
    motion.move_z_by(step_z_um);
    at = session.plate_position;
    fprintf('Focus up %g um: Z %.0f um\n', step_z_um, at.z_um);
    motion.move_z_by(-step_z_um);
    at = session.plate_position;
    position.z_um = at.z_um;
    fprintf('Focus back: Z %.0f um\n', position.z_um);
    % To a height of your own, in um: motion.move_z(4000)
end

if has.has_turret
    motion.move_turret(turret_slot);
    fprintf('Turret: slot %d\n', double(motion.turret_status.slot));
end
