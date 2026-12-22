classdef lvp
% LumaViewPro's REST server from MATLAB: one request and its answer.
%
%   answer = lvp.call('GET', '/scope/capabilities');
%   job = lvp.call('POST', '/manual_capture/start_save_still', struct('bullseye', false, 'crosshairs', false));
%   job = lvp.ended_as(lvp.wait(job), 'completed');
%   [status, problem] = lvp.request('POST', '/scope/motion/start_move_z', struct('z_um', 1000000));
%   lvp.download(['/files/' lvp.escaped(name)], 'still.tiff');
%   still = lvp.still(struct('channel', 'BF'));
%   pixels = lvp.live_frame();
%
% Every example here calls it; a program of your own uses it by keeping a
% copy of this file in its folder. The server is the one at LVP_HOST, on
% the port LVP_PORT names (this computer, 127.0.0.1, and 8000 as shipped):
% setenv('LVP_PORT', '8001') for another port, and
% setenv('LVP_HOST', '192.168.1.20') for a server on another computer, by
% its address. The guide's MATLAB page (docs/guide/matlab.md) says why it is
% written this way.

    methods (Static)
        function answer = call(method, path, body, varargin)
        % The answer to one request, decoded from JSON. An answer it did not
        % expect, a problem among them, ends the script, printed. A call that
        % starts an operation answers its job, which lvp.wait waits for; any
        % other call is waited for however long it runs, and its own answer
        % handed back. VARARGIN is header names and values; a Prefer header
        % among them is the wait asked for in place of that, and a call that
        % outlives it answers its job (202).
            if nargin < 3
                body = [];
            end
            waits = ~any(strcmpi(varargin(1:2:end), 'Prefer'));
            if waits
                varargin = [varargin, {'Prefer', 'wait=60'}];
            end
            [status, answer, response] = lvp.request(method, path, body, varargin{:});
            if status >= 300
                error('%s %s answered %d:\n%s', method, path, status, jsonencode(answer));
            end
            % The server names the wait it applied on the job of a call that
            % outlived it, and never on an operation's, answered at once.
            if waits && status == 202 && ~isempty(response.getFields('Preference-Applied'))
                job = lvp.ended_as(lvp.wait(answer), 'completed');
                answer = job.result;
            end
        end

        function [status, answer, response] = request(method, path, body, varargin)
        % One request: its status, its answer decoded from JSON (empty for
        % none), a refusal's problem among them, and the response, for its
        % headers. BODY is a struct sent as JSON, or [] for none; VARARGIN is
        % header names and values.
            if nargin < 3
                body = [];
            end
            [status, bytes, response] = lvp.send(method, path, body, Inf, varargin{:});
            answer = [];
            if ~isempty(bytes)
                answer = jsondecode(native2unicode(bytes(:)', 'UTF-8'));
            end
        end

        function download(path, file)
        % Saves the file the server answers PATH with to FILE, or ends the
        % script with the problem it was answered.
            [status, bytes] = lvp.send('GET', path, [], Inf);
            if status ~= 200
                error('GET %s answered %d:\n%s', path, status, native2unicode(bytes(:)', 'UTF-8'));
            end
            lvp.write(bytes, file);
        end

        function taken = still(body, varargin)
        % A still saved nowhere, in one request (POST /still), as a struct:
        % .image, its pixels at the camera's own depth, rows by columns, of
        % the class the server names (uint8 or uint16); .record, the
        % instrument as the frame was taken; .significant_bits, the depth the
        % pixels reach. BODY is a struct of the still's arguments,
        % struct('channel', 'BF') for the shown channel's stored settings, or
        % [] for the camera as set; VARARGIN is header names and values, as
        % lvp.call takes them. Each call keeps the next frame the camera
        % delivers. A refusal, or an answer it cannot read, ends the script,
        % printed.
            if nargin < 1
                body = [];
            end
            [status, bytes, response] = lvp.send('POST', '/still', body, Inf, varargin{:});
            if status ~= 200
                error('POST /still answered %d:\n%s', status, native2unicode(bytes(:)', 'UTF-8'));
            end
            bytes = bytes(:);
            record_bytes = str2double(lvp.header(response, 'X-Record-Length'));
            shape = str2double(strsplit(lvp.header(response, 'X-Image-Shape'), ','));
            dtype = lvp.header(response, 'X-Image-Dtype');
            % The pixels come row by row, little-endian, as every computer
            % MATLAB runs on holds them, so typecast reads them unswapped.
            widths = struct('uint8', 1, 'uint16', 2);
            if ~isfield(widths, dtype)
                error('POST /still answered pixels of type %s, which lvp.still does not read', dtype);
            end
            if numel(shape) ~= 2 || any(isnan(shape)) || numel(bytes) - record_bytes ~= prod(shape) * widths.(dtype)
                error('POST /still answered %d bytes for a %s record and a %s image of %s', ...
                    numel(bytes), lvp.header(response, 'X-Record-Length'), ...
                    lvp.header(response, 'X-Image-Shape'), dtype);
            end
            taken.record = jsondecode(native2unicode(bytes(1:record_bytes)', 'UTF-8'));
            % MATLAB fills an array column by column: the rows laid out one
            % after another are its columns, transposed.
            taken.image = reshape(typecast(bytes(record_bytes + 1:end), dtype), shape(2), shape(1))';
            taken.significant_bits = str2double(lvp.header(response, 'X-Significant-Bits'));
        end

        function pixels = live_frame()
        % The newest frame of the live view, as an image array: what the
        % camera sees now, saved nowhere and changing no setting
        % (GET /live.jpg, half the camera's width). [] when the camera sent
        % no frame in the 2 s the server waits for one: test it with isempty,
        % and ask again at once, since a pause can miss a slow camera's
        % frames. Any other refusal, or no answer in 10 s, ends the script,
        % printed.
            [status, bytes] = lvp.send('GET', '/live.jpg', [], 10);
            if status == 503
                problem = jsondecode(native2unicode(bytes(:)', 'UTF-8'));
                if strcmp(problem.reason, 'no_frame_yet')
                    pixels = [];
                    return
                end
            end
            if status ~= 200
                error('GET /live.jpg answered %d:\n%s', status, native2unicode(bytes(:)', 'UTF-8'));
            end
            % imread reads a file, never bytes, so the JPEG passes through one.
            file = [tempname '.jpg'];
            lvp.write(bytes, file);
            deleting = onCleanup(@() delete(file));
            pixels = imread(file);
        end

        function encoded = escaped(name)
        % NAME, a name in the live folder, with each part between its
        % slashes percent-encoded as UTF-8, so a space, # or % in a
        % protocol's name reaches the server as it is.
            parts = strsplit(name, '/');
            for k = 1:numel(parts)
                part = '';
                for byte = unicode2native(parts{k}, 'UTF-8')
                    if isstrprop(char(byte), 'alphanum') && byte < 128 || any(byte == '-._~')
                        part = [part char(byte)]; %#ok<AGROW>
                    else
                        part = [part sprintf('%%%02X', byte)]; %#ok<AGROW>
                    end
                end
                parts{k} = part;
            end
            encoded = strjoin(parts, '/');
        end

        function job = wait(job)
        % JOB once it has ended, however long it runs: each read waits up to
        % the server's 60 s, and is repeated while the job is still running.
            job = lvp.call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60');
            while strcmp(job.status, 'running')
                job = lvp.call('GET', ['/jobs/' job.id], [], 'Prefer', 'wait=60');
            end
        end

        function job = ended_as(job, status)
        % A job's read answers 200 however the job ended, so its end is
        % checked: this passes the job on if it ended STATUS ('completed',
        % 'stopped', 'failed'), or ends the script naming how it ended, with
        % its problem when it has one.
            if ~strcmp(job.status, status)
                if isfield(job, 'error')
                    error('the job ended %s, not %s: %s', job.status, status, jsonencode(job.error));
                end
                error('the job ended %s, not %s', job.status, status);
            end
        end
    end

    methods (Static, Access = private)
        function address = url(path)
        % PATH's address on the server at LVP_HOST (127.0.0.1 unset) and
        % LVP_PORT (8000 unset).
            host = getenv('LVP_HOST');
            if isempty(host)
                host = '127.0.0.1';
            end
            port = getenv('LVP_PORT');
            if isempty(port)
                port = '8000';
            end
            address = ['http://' host ':' port '/api/v1' path];
        end

        function value = header(response, name)
        % The value of RESPONSE's header NAME, matched whatever its case, as
        % text; the script ends if the answer has none.
            field = response.getFields(name);
            if isempty(field)
                error('the answer carries no %s header', name);
            end
            value = char(field(1).Value);
        end

        function write(bytes, file)
        % BYTES as the file FILE, or the script's end, saying why not.
            [fid, why] = fopen(file, 'w');
            if fid < 0
                error('cannot write %s: %s', file, why);
            end
            fwrite(fid, bytes);
            fclose(fid);
        end

        function [status, bytes, response] = send(method, path, body, limit_s, varargin)
        % The status and the raw bytes of the answer to one request, and the
        % answer itself, for its headers. LIMIT_S is the longest wait for the
        % answer to begin, in seconds, past which the script ends; Inf for a
        % call that may run long.
            header = matlab.net.http.HeaderField.empty;
            for k = 1:2:numel(varargin)
                header(end + 1) = matlab.net.http.HeaderField(varargin{k}, varargin{k + 1}); %#ok<AGROW>
            end
            message = matlab.net.http.RequestMessage(method, header);
            if isempty(body) && any(strcmp(method, {'POST', 'PUT'}))
                % MATLAB warns at a POST or PUT with no body, so one with
                % nothing to send sends {}, which the server reads as none.
                body = struct();
            end
            if isstruct(body)
                % Encoded here and sent as its Payload, so MATLAB sends the
                % text as it is.
                message.Header = [message.Header, matlab.net.http.field.ContentTypeField('application/json')];
                message.Body = matlab.net.http.MessageBody();
                message.Body.Payload = jsonencode(body);
            end
            % A 4xx or 5xx is answered, not raised: the caller reads its
            % problem. ConvertResponse off leaves every answer unconverted, a
            % problem's application/problem+json among them; SavePayload
            % keeps its bytes in Payload, which MATLAB otherwise empties.
            options = matlab.net.http.HTTPOptions('ConvertResponse', false, 'SavePayload', true);
            % An older MATLAB may have no ResponseTimeout, and waits unlimited.
            if isfinite(limit_s) && isprop(options, 'ResponseTimeout')
                options.ResponseTimeout = limit_s;
            end
            response = message.send(lvp.url(path), options);
            status = double(response.StatusCode);
            bytes = response.Body.Payload;
        end
    end
end
