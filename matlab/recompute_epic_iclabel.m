function summary = recompute_epic_iclabel(target_dir, seg_ids)
    % Recompute noisy_labels in existing EPIC subj-XXX.mat files.
    %
    % Loads each subj-XXX.mat written by build_test_epic_dataset.m, reruns
    % ICLabel on the samples where at least one channel is non-zero (see
    % iclabel_nonzero_samples.m) and writes back ONLY noisy_labels with
    % save(..., '-append'). 'data' and every other variable stay unchanged.
    %
    % Usage:
    %   recompute_epic_iclabel()                  % all files in data/epic/raw_data_and_IC_labels
    %   recompute_epic_iclabel(target_dir)        % all subj-*.mat files in target_dir
    %   recompute_epic_iclabel(target_dir, [1 875])  % only these segment ids
    %
    % Returns a table with one row per segment: number of all-zero samples,
    % NaN rows before/after, max abs difference from the stored labels and
    % number of top-class changes (among rows that were valid before).

    home = getenv('HOME');
    epic_path = fullfile(home, "personal_repos/ICWaves/data/epic/");
    if nargin < 1 || isempty(target_dir)
        target_dir = fullfile(epic_path, 'raw_data_and_IC_labels');
    end

    if isempty(which('iclabel'))
        eeglab('nogui');
    end

    % Same channel positions as build_test_epic_dataset.m
    load(fullfile(epic_path, 'scripts/eeg_channel_positions.mat'), 'eeg_channel_positions');
    eeg_channels_names = ["FP1","FP2","F3","F4","C3","C4","P3","P4","O1","O2","F7","F8","T7","T8","P7","P8","FZ","CZ","PZ"];
    channel_indices = ismember({eeg_channel_positions.labels}, eeg_channels_names);
    eeg_channel_positions = eeg_channel_positions(channel_indices);

    files = dir(fullfile(target_dir, 'subj-*.mat'));
    file_ids = cellfun(@(n) sscanf(n, 'subj-%d.mat'), {files.name});
    if nargin >= 2 && ~isempty(seg_ids)
        missing = setdiff(seg_ids, file_ids);
        assert(isempty(missing), 'Missing files for segments: %s', mat2str(missing));
        files = files(ismember(file_ids, seg_ids));
        file_ids = file_ids(ismember(file_ids, seg_ids));
    end
    n_files = numel(files);
    assert(n_files > 0, 'No subj-*.mat files found in %s', target_dir);

    segment = file_ids(:);
    n_zero = zeros(n_files, 1);
    nan_rows_before = zeros(n_files, 1);
    nan_rows_after = zeros(n_files, 1);
    max_abs_diff = nan(n_files, 1);
    top_class_changes = zeros(n_files, 1);

    t_start = tic;
    for i = 1:n_files
        f = fullfile(files(i).folder, files(i).name);
        S = load(f, 'data', 'srate', 'icaweights', 'icasphere', 'noisy_labels');
        old = S.noisy_labels;

        [noisy_labels, n_zero(i)] = iclabel_nonzero_samples( ...
            S.data, eeg_channel_positions, S.srate, S.icaweights, S.icasphere);
        assert(isequal(size(noisy_labels), size(old)));

        old_nan = any(isnan(old), 2);
        nan_rows_before(i) = nnz(old_nan);
        nan_rows_after(i) = nnz(any(isnan(noisy_labels), 2));
        if any(~old_nan)
            max_abs_diff(i) = max(abs(noisy_labels(~old_nan, :) - old(~old_nan, :)), [], 'all');
            [~, old_top] = max(old(~old_nan, :), [], 2);
            [~, new_top] = max(noisy_labels(~old_nan, :), [], 2);
            top_class_changes(i) = nnz(old_top ~= new_top);
        end

        save(f, 'noisy_labels', '-append');
        fprintf('[%d/%d] %s: %d zero samples, NaN rows %d -> %d, max |diff| %.3g, top-class changes %d\n', ...
            i, n_files, files(i).name, n_zero(i), nan_rows_before(i), nan_rows_after(i), ...
            max_abs_diff(i), top_class_changes(i));
    end
    elapsed = toc(t_start);

    summary = table(segment, n_zero, nan_rows_before, nan_rows_after, max_abs_diff, top_class_changes);

    padded = n_zero > 0;
    fprintf('\n=== recompute_epic_iclabel summary ===\n');
    fprintf('Directory:                      %s\n', target_dir);
    fprintf('Segments processed:             %d (%.1f s, %.2f s/segment)\n', n_files, elapsed, elapsed / n_files);
    fprintf('Segments with zero padding:     %d\n', nnz(padded));
    fprintf('Segments with NaN rows before:  %d (%d rows)\n', nnz(nan_rows_before > 0), sum(nan_rows_before));
    fprintf('Segments with NaN rows after:   %d (%d rows)\n', nnz(nan_rows_after > 0), sum(nan_rows_after));
    fprintf('Unpadded segments changed:      %d (max |diff| %.3g)\n', ...
        nnz(~padded & max_abs_diff > 0), max([0; max_abs_diff(~padded)]));
    fprintf('Top-class changes (padded):     %d ICs in %d segments\n', ...
        sum(top_class_changes(padded)), nnz(top_class_changes(padded) > 0));
    if any(nan_rows_after > 0)
        fprintf('Segments still with NaN rows: %s\n', mat2str(segment(nan_rows_after > 0)'));
    end
    assert(sum(nan_rows_after) == 0, 'ICLabel still returned NaN rows in %d segments', nnz(nan_rows_after > 0));
end
