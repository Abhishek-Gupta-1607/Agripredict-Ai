import React, { useEffect, useState } from 'react';
import { Tractor } from 'lucide-react';
import { farmApi } from '../services/api';
import type { Farm, LocationItem } from '../types/api';

export const FarmsPage: React.FC = () => {
  const [farms, setFarms] = useState<Farm[]>([]);
  const [locations, setLocations] = useState<LocationItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [name, setName] = useState('');
  const [state, setState] = useState('Punjab');
  const [district, setDistrict] = useState('Ludhiana');
  const [area, setArea] = useState('4.0');
  const [irrigationType, setIrrigationType] = useState('tubewell');
  const [soilPh, setSoilPh] = useState('7.4');
  const [nStatus, setNStatus] = useState('low');
  const [error, setError] = useState('');
  const [success, setSuccess] = useState('');

  const loadData = () => {
    Promise.all([farmApi.list(), farmApi.locations()])
      .then(([f, locs]) => {
        setFarms(f);
        setLocations(locs);
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadData();
  }, []);

  const states = Array.from(new Set(locations.map((l) => l.state))).sort();
  const districts = locations.filter((l) => l.state === state).map((l) => l.district);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setSuccess('');
    try {
      await farmApi.create({
        name,
        state,
        district,
        area_hectares: parseFloat(area),
        irrigation_type: irrigationType,
        soil_n_status: nStatus,
        soil_ph: soilPh ? parseFloat(soilPh) : null,
      });
      setName('');
      setSuccess('Farm registered successfully.');
      loadData();
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Failed to create farm.');
    }
  };

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold text-slate-900">Farm Registration & Details</h1>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <form onSubmit={handleCreate} className="bg-white p-6 rounded-xl border border-slate-200 space-y-4">
          <h2 className="font-bold text-slate-900">Register New Farm</h2>
          {error && <div className="p-2.5 bg-red-50 text-red-700 text-xs rounded-lg">{error}</div>}
          {success && <div className="p-2.5 bg-green-50 text-green-700 text-xs rounded-lg">{success}</div>}

          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1">Farm Name</label>
            <input
              required
              minLength={2}
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g., North Wheat Plot"
              className="w-full px-3 py-2 border rounded-lg text-sm"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">State</label>
              <select
                value={state}
                onChange={(e) => {
                  setState(e.target.value);
                  const first = locations.find((l) => l.state === e.target.value);
                  if (first) setDistrict(first.district);
                }}
                className="w-full px-3 py-2 border rounded-lg text-sm bg-white"
              >
                {(states.length > 0 ? states : ['Punjab']).map((s) => (
                  <option key={s} value={s}>{s}</option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">District</label>
              <select
                value={district}
                onChange={(e) => setDistrict(e.target.value)}
                className="w-full px-3 py-2 border rounded-lg text-sm bg-white"
              >
                {(districts.length > 0 ? districts : ['Ludhiana']).map((d) => (
                  <option key={d} value={d}>{d}</option>
                ))}
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Area (Hectares)</label>
              <input
                type="number"
                step="0.01"
                min="0.01"
                required
                value={area}
                onChange={(e) => setArea(e.target.value)}
                className="w-full px-3 py-2 border rounded-lg text-sm"
              />
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Irrigation</label>
              <select
                value={irrigationType}
                onChange={(e) => setIrrigationType(e.target.value)}
                className="w-full px-3 py-2 border rounded-lg text-sm bg-white"
              >
                <option value="tubewell">Tubewell</option>
                <option value="canal">Canal</option>
                <option value="drip">Drip</option>
                <option value="rainfed">Rainfed</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Soil N Status</label>
              <select value={nStatus} onChange={(e) => setNStatus(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm bg-white">
                <option value="low">Low</option>
                <option value="medium">Medium</option>
                <option value="high">High</option>
              </select>
            </div>
            <div>
              <label className="block text-xs font-semibold text-slate-600 mb-1">Soil pH</label>
              <input
                type="number"
                step="0.1"
                min="0"
                max="14"
                value={soilPh}
                onChange={(e) => setSoilPh(e.target.value)}
                className="w-full px-3 py-2 border rounded-lg text-sm"
              />
            </div>
          </div>

          <button type="submit" className="w-full py-2.5 rounded-lg bg-agri-700 text-white font-semibold text-sm hover:bg-agri-800">
            Save Farm
          </button>
        </form>

        <div className="lg:col-span-2 space-y-4">
          <h2 className="font-bold text-slate-900">Your Registered Farms ({farms.length})</h2>
          {loading ? (
            <p className="text-sm text-slate-500">Loading farms...</p>
          ) : farms.length === 0 ? (
            <div className="bg-white p-8 rounded-xl border border-dashed text-center text-sm text-slate-500">
              No farms registered yet. Use the form on the left to add one.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {farms.map((f) => (
                <div key={f.id} className="bg-white p-5 rounded-xl border border-slate-200 shadow-sm">
                  <div className="flex items-center gap-2 text-agri-800 font-bold">
                    <Tractor className="w-4 h-4" />
                    <span>{f.name}</span>
                  </div>
                  <p className="text-sm text-slate-600 mt-1">
                    {f.location.district}, {f.location.state}
                  </p>
                  <div className="mt-3 flex flex-wrap gap-2 text-xs">
                    <span className="px-2.5 py-1 rounded-full bg-agri-50 text-agri-800 font-medium">
                      {f.area_hectares} ha
                    </span>
                    <span className="px-2.5 py-1 rounded-full bg-slate-100 text-slate-700">
                      {f.irrigation_type}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
