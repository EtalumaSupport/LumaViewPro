classdef lvpy
% LumaViewPro's Python, set up for MATLAB. The examples beside this file
% connect with it; so can a script of your own.
%
%   session = lvpy.connect();            % opens the microscope and homes it
%   session = lvpy.connect('simulate');  % opens the simulated one instead
%   pixels = lvpy.picture(still);        % a still's or a frame's image, uint8 or uint16
%   record = lvpy.record(still);         % what the scope was, as a struct
%   lvpy.lights_off();                   % every light off, whatever happened
%   lvpy.disconnect();                   % closes the scope
%
% Everything else is LumaViewPro's own API, called on the session:
%
%   scope = session.scope;
%   scope.illumination.led_on('BF', 5);
%   still = session.capture_still();
%
% The session stays open between scripts, and connect() answers the same
% one at once, after "clear all" too. Close it with lvpy.disconnect() before
% opening LumaViewPro's window: one program at a time has the scope.
%
% It needs LumaViewPro's source, installed with its install script, on the
% computer the scope is plugged into; and MATLAB R2024b or later for Python
% 3.12, R2026a or later for 3.13. It sets the Python this MATLAB uses
% (pyenv), which MATLAB remembers.
%
% Leave this file where it is, since it finds LumaViewPro from its own
% place in it. A script of your own, kept anywhere, starts with
%
%   addpath('/path/to/LumaViewPro/docs/api_examples/matlab/python')

    methods (Static)

        function session = connect(which)
            % The open session, or a new one: 'scope' (as with no argument) or 'simulate'.
            if nargin < 1
                which = 'scope';
            end
            if ~any(strcmp(which, {'scope', 'simulate'}))
                error('lvpy:which', 'lvpy.connect takes ''scope'' or ''simulate''.');
            end
            folder = lvpy.folder();
            lumascope = lvpy.start_python(folder);
            session = lvpy.kept(lumascope);
            if ~isempty(session)
                if ~strcmp(getenv('LVPY_OPEN'), which)
                    error('lvpy:other_open', ...
                        'The other one is open (the scope, or the simulated scope). Close it first: lvpy.disconnect()');
                end
                return
            end
            session = lvpy.open_session(lumascope, folder, which);
            fprintf('Homing\n');
            try
                session.startup_motion();
            catch problem
                lvpy.disconnect();   % a scope that did not home is not kept
                rethrow(problem);
            end
            fprintf('Ready\n');
        end

        function disconnect()
            % Turns the lights off and lets go of the scope. Nothing open is fine.
            if isempty(getenv('LVPY_OPEN'))
                return
            end
            if lvpy.python_answers()
                session = lvpy.kept(py.importlib.import_module('lumascope'));
                if ~isempty(session)
                    session.shutdown();
                end
            else
                lvpy.lights_off();
            end
            setenv('LVPY_OPEN', '');
        end

        function still_open = lights_off()
            % Every light off; true while the session is still open after it.
            %
            % From MATLAB R2026b, Ctrl-C during a Python call ends Python, and
            % the session with it, while the light stays on. Python is then
            % started again: connecting turns every light off.
            still_open = false;
            which = getenv('LVPY_OPEN');
            if isempty(which)
                return
            end
            if lvpy.python_answers()
                session = lvpy.kept(py.importlib.import_module('lumascope'));
                if ~isempty(session)
                    session.scope.illumination.leds_off();
                    still_open = true;
                end
                return
            end
            terminate(pyenv);
            setenv('LVPY_OPEN', '');
            if strcmp(which, 'scope')
                fprintf('Python was stopped. Connecting again to turn the light off\n');
                folder = lvpy.folder();
                session = lvpy.open_session(lvpy.start_python(folder), folder, which);
                session.shutdown();
                setenv('LVPY_OPEN', '');
                fprintf('The light is off, and the scope is closed\n');
            end
        end

        function pixels = picture(taken)
            % The image of a still or a frame: uint8, or uint16 where the camera's pixels are deeper.
            if double(taken.significant_bits) > 8
                pixels = uint16(taken.image);
            else
                pixels = uint8(taken.image);
            end
        end

        function facts = record(still)
            % A still's record as a struct, which a .mat file can hold (Python's own cannot be saved).
            as_text = py.getattr(py.importlib.import_module('builtins'), 'str');
            text = py.json.dumps(still.record.to_dict(), default=as_text);
            facts = jsondecode(char(text));
        end

        function place = folder()
            % The LumaViewPro folder, four above this file's.
            place = fileparts(mfilename('fullpath'));
            for up = 1:4
                place = fileparts(place);
            end
            if ~isfile(fullfile(place, 'lumaviewpro_qt.py'))
                error('lvpy:folder', ...
                    'lvpy.m is not in a LumaViewPro source folder. Use it where it came, and reach it with addpath.');
            end
        end

    end

    methods (Static, Access = private)

        function lumascope = start_python(folder)
            % LumaViewPro's Python, running in a process of its own, and its lumascope package.
            env = pyenv;
            if strcmp(char(env.Status), 'Loaded')
                if ~strcmp(char(env.ExecutionMode), 'OutOfProcess')
                    error('lvpy:in_process', ...
                        'Python is already running inside MATLAB. Restart MATLAB, then run this first.');
                end
                if ~lvpy.python_answers()
                    terminate(env);
                    setenv('LVPY_OPEN', '');
                end
            end
            if ~strcmp(char(pyenv().Status), 'Loaded')
                if ispc
                    python = fullfile(folder, 'venv', 'Scripts', 'python.exe');
                else
                    python = fullfile(folder, 'venv', 'bin', 'python');
                end
                if ~isfile(python)
                    error('lvpy:venv', ...
                        'LumaViewPro''s Python is not at %s. Run LumaViewPro''s install script first.', python);
                end
                fprintf('Starting LumaViewPro''s Python\n');
                pyenv(Version=python, ExecutionMode='OutOfProcess');
            end
            try
                lumascope = py.importlib.import_module('lumascope');
            catch problem
                if contains(problem.message, 'No module named ''lumascope''')
                    error('lvpy:other_python', ...
                        'MATLAB is using another Python. Run terminate(pyenv), then this again.');
                end
                rethrow(problem);
            end
        end

        function session = open_session(lumascope, folder, which)
            % A new session, kept in Python, where "clear all" does not reach it.
            fprintf('Connecting to the %s\n', strrep(which, 'simulate', 'simulated scope'));
            settings = lumascope.ScopeSession.load_user_settings(folder);
            session = lumascope.ScopeSession.create( ...
                settings, installation_path=folder, simulate=strcmp(which, 'simulate'));
            py.setattr(lumascope, 'matlab_session', session);
            setenv('LVPY_OPEN', which);
        end

        function session = kept(lumascope)
            % The session open in Python, or [] when there is none.
            session = [];
            if ~py.hasattr(lumascope, 'matlab_session')
                return
            end
            held = py.getattr(lumascope, 'matlab_session');
            state = char(py.str('{0.status.live_work.lifecycle}').format(held));
            if strcmp(state, 'open')
                session = held;
            end
        end

        function answers = python_answers()
            % Whether Python is running and answers a call.
            answers = strcmp(char(pyenv().Status), 'Loaded');
            if answers
                try
                    py.len(py.list());
                catch
                    answers = false;
                end
            end
        end

    end
end
