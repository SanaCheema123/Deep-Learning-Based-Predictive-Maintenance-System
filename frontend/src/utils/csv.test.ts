import { describe, expect, it, vi } from 'vitest';
import { MAX_CSV_BYTES, validateCsv, validateCsvFile } from './csv';

const fd001 = 'cycle,setting_1,setting_2,setting_3,sensor_2,sensor_3,sensor_4,sensor_6,sensor_7,sensor_8,sensor_9,sensor_10,sensor_11,sensor_12,sensor_13,sensor_14,sensor_15,sensor_17,sensor_20,sensor_21\n1,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1';

describe('validateCsv', () => {
  it('accepts a row with the complete FD001 raw feature contract', () => {
    expect(validateCsv(fd001, 'FD001')).toBeNull();
  });

  it('reports missing named features', () => {
    expect(validateCsv('cycle,sensor_2\n1,1', 'FD001')).toContain('Missing required columns');
  });

  it('rejects cycles that do not increase', () => {
    expect(validateCsv(`${fd001}\n1,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1`, 'FD001')).toContain('strictly increasing');
  });

  it('rejects extra columns before sending data to the API', () => {
    expect(validateCsv(fd001.replace('cycle,', 'cycle,extra,').replace('\n1,', '\n1,0,'), 'FD001')).toContain('Unexpected columns');
  });

  it('rejects a .txt file before reading or parsing its contents', async () => {
    const text = vi.fn(async () => 'not a CSV');
    await expect(validateCsvFile({ name: 'qa_unsupported_file_test.txt', size: 9, text }, 'FD001'))
      .resolves.toBe('Unsupported file format. Please upload a .csv file.');
    expect(text).not.toHaveBeenCalled();
  });

  it('allows a .csv file to proceed to content validation', async () => {
    await expect(validateCsvFile({ name: 'engine.CSV', size: fd001.length, text: async () => fd001 }, 'FD001'))
      .resolves.toBeNull();
  });

  it('rejects oversized CSV files before reading their contents', async () => {
    const text = vi.fn(async () => fd001);
    await expect(validateCsvFile({ name: 'engine.csv', size: MAX_CSV_BYTES + 1, text }, 'FD001'))
      .resolves.toContain('1,000,000-byte upload limit');
    expect(text).not.toHaveBeenCalled();
  });
});
