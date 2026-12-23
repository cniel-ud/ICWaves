function [noisy_labels, n_zero] = iclabel_nonzero_samples(data, chanlocs, srate, icaweights, icasphere)
    % Run ICLabel on the samples where at least one channel is non-zero.
    %
    % Some EPIC segments are zero-padded: a leading and a trailing block
    % where ALL channels are exactly zero. ICLabel computes its PSD feature
    % as the median over 1-second windows, so those blocks either bias the
    % PSD or, when at least half of the windows are all-zero, make ICLabel
    % return all-NaN probabilities. Dropping the all-zero columns before
    % calling ICLabel avoids both problems. The caller's data is not
    % modified.
    %
    % Returns:
    %   noisy_labels: n_comps x 7 ICLabel probabilities
    %   n_zero: number of all-zero samples dropped

    keep = any(data ~= 0, 1);
    n_zero = nnz(~keep);

    icawinv = pinv(icaweights * icasphere);
    % create_eeg_structure sets EEG.pnts and EEG.xmax from size(data, 2)
    EEG = create_eeg_structure(data(:, keep), chanlocs, srate, icaweights, icasphere, icawinv);
    assert(EEG.pnts == nnz(keep));
    EEG = iclabel(EEG);
    noisy_labels = EEG.etc.ic_classification.ICLabel.classifications;
end
