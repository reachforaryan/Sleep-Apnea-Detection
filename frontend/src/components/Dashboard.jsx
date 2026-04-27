import React, { useState, useEffect } from 'react';
import {
  Activity,
  HeartPulse,
  Mic,
  Clock,
  AlertTriangle,
  CheckCircle,
  TrendingUp,
  BrainCircuit,
  Volume2
} from 'lucide-react';
import { BentoCard } from './BentoCards';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line
} from 'recharts';
import { useLocation } from 'react-router-dom';

// Mock Data
const timelineData = [
  { time: '22:00', events: 2, noise: 40 },
  { time: '23:00', events: 5, noise: 45 },
  { time: '00:00', events: 12, noise: 60 },
  { time: '01:00', events: 18, noise: 70 },
  { time: '02:00', events: 8, noise: 50 },
  { time: '03:00', events: 15, noise: 65 },
  { time: '04:00', events: 4, noise: 42 },
  { time: '05:00', events: 6, noise: 44 },
];

const sleepStageData = [
  { name: 'Wake', value: 10, color: '#f87171' },
  { name: 'REM', value: 20, color: '#fbbf24' },
  { name: 'Light (N1/N2)', value: 50, color: '#7b83c2' },
  { name: 'Deep (N3)', value: 20, color: '#a7afe0' },
];

export const Dashboard = () => {
  const [mounted, setMounted] = useState(false);
  const location = useLocation();

  useEffect(() => {
    setMounted(true);
  }, []);

  const analysisData = location.state?.analysisData;
  const currentTimelineData = analysisData?.timelineData || timelineData;
  const durationHours = analysisData?.duration?.hours?.toString().padStart(2, '0') || '08';
  const durationMinutes = analysisData?.duration?.minutes?.toString().padStart(2, '0') || '14';

  if (!mounted) return null;

  return (
    <div className="min-h-screen bg-sleep-950 text-white p-4 md:p-8 font-sans">
      <header className="mb-8 pl-2">
        <h1 className="text-3xl md:text-4xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-sleep-300 to-brand-accent">
          Dashboard Overview
        </h1>
        <p className="text-sleep-400 mt-2">Acoustic AHI Diagnostics Dashboard</p>
      </header>

      {/* Main Bento Grid */}
      <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-4 gap-6 auto-rows-[160px]">

        {/* Diagnosis Card - Large Span */}
        <BentoCard className="md:col-span-2 lg:col-span-2 row-span-2 flex flex-col justify-between" title="Clinical Diagnosis">
          <div className="flex flex-col h-full bg-gradient-to-br from-brand-danger/10 to-transparent rounded-xl p-4 border border-brand-danger/20">
            <div className="flex justify-between items-start">
              <div>
                <h2 className="text-5xl font-extrabold text-white">Severely Elevated</h2>
                <p className="text-brand-danger mt-2 font-medium flex items-center gap-2">
                  <AlertTriangle size={18} /> High Risk of Obstructive Sleep Apnea
                </p>
              </div>
              <div className="bg-sleep-800 p-4 rounded-2xl flex flex-col items-center justify-center border border-sleep-700 shadow-xl">
                <span className="text-4xl font-black text-brand-accent">{analysisData?.ahi || 42.5}</span>
                <span className="text-xs text-sleep-400 font-bold uppercase tracking-widest mt-1">AHI / hr</span>
              </div>
            </div>

            <div className="mt-auto pt-6 grid grid-cols-3 gap-4">
              <div className="bg-sleep-900/50 rounded-lg p-3">
                <div className="text-sleep-400 text-xs mb-1">Total Events</div>
                <div className="text-2xl font-bold text-white">{analysisData?.total_events || 340}</div>
              </div>
              <div className="bg-sleep-900/50 rounded-lg p-3">
                <div className="text-sleep-400 text-xs mb-1">Apneas</div>
                <div className="text-2xl font-bold text-white">{analysisData?.total_events ? Math.floor(analysisData.total_events * 0.55) : 185}</div>
              </div>
              <div className="bg-sleep-900/50 rounded-lg p-3">
                <div className="text-sleep-400 text-xs mb-1">Hypopneas</div>
                <div className="text-2xl font-bold text-white">{analysisData?.total_events ? Math.ceil(analysisData.total_events * 0.45) : 155}</div>
              </div>
            </div>
          </div>
        </BentoCard>

        {/* Model Confidence Card */}
        <BentoCard title="Model Confidence" className="col-span-1 row-span-1 justify-center items-center relative overflow-hidden">
          <div className="absolute top-0 right-0 p-4 opacity-10">
            <BrainCircuit size={64} />
          </div>
          <div className="text-center z-10">
            <div className="inline-flex items-center justify-center w-20 h-20 rounded-full border-4 border-brand-accent/30 mb-2 relative">
              <span className="text-2xl font-bold text-brand-accent">{analysisData?.model_confidence || 87}%</span>
              <svg className="absolute inset-0 w-full h-full -rotate-90">
                <circle cx="36" cy="36" r="34" stroke="currentColor" strokeWidth="4" fill="transparent" className="text-brand-accent" strokeDasharray="213" strokeDashoffset={213 - (213 * (analysisData?.model_confidence || 87)) / 100} />
              </svg>
            </div>
          </div>
        </BentoCard>

        {/* Duration Card */}
        <BentoCard title="Recording Duration" className="col-span-1 row-span-1 justify-center relative">
          <div className="absolute top-4 right-4 text-sleep-500">
            <Clock size={24} />
          </div>
          <div className="text-4xl font-extrabold text-white mt-2">{durationHours}<span className="text-lg text-sleep-400 font-normal">h</span> {durationMinutes}<span className="text-lg text-sleep-400 font-normal">m</span></div>
          <div className="text-sm text-brand-accent mt-2 flex items-center gap-1">
            <CheckCircle size={14} /> Full night analyzed
          </div>
        </BentoCard>

        {/* Sleep Stages Donut Chart */}
        <BentoCard title="Sleep Stage Estimate" className="col-span-1 md:col-span-2 row-span-2">
          <div className="h-full w-full flex items-center">
            <div className="w-1/2 h-full -ml-4">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={sleepStageData}
                    cx="50%"
                    cy="50%"
                    innerRadius={50}
                    outerRadius={70}
                    paddingAngle={5}
                    dataKey="value"
                    stroke="none"
                  >
                    {sleepStageData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{ backgroundColor: '#101223', border: 'none', borderRadius: '8px', color: '#fff' }}
                    itemStyle={{ color: '#fff' }}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="w-1/2 flex flex-col justify-center gap-3">
              {sleepStageData.map((stage, i) => (
                <div key={i} className="flex items-center gap-2">
                  <div className="w-3 h-3 rounded-full" style={{ backgroundColor: stage.color }}></div>
                  <span className="text-sm text-sleep-300 font-medium">{stage.name}</span>
                  <span className="ml-auto text-sm font-bold text-white">{stage.value}%</span>
                </div>
              ))}
            </div>
          </div>
        </BentoCard>

        {/* Snore Index Card */}
        <BentoCard className="col-span-1 row-span-1 bg-gradient-to-br from-sleep-800 to-sleep-900 border-t-4 border-t-sleep-500" title="Snore Index">
          <div className="flex items-end justify-between mt-2">
            <div>
              <div className="text-4xl font-bold text-white">41.2</div>
              <div className="text-sm text-sleep-400">events per hour</div>
            </div>
            <Volume2 className="text-sleep-500" size={32} />
          </div>
        </BentoCard>

        {/* SPO2 Mock Card */}
        <BentoCard className="col-span-1 row-span-1" title="Lowest SpO2 Drop">
          <div className="flex items-end gap-3 mt-2">
            <div className="text-4xl font-bold text-white">82<span className="text-2xl text-sleep-400">%</span></div>
            <TrendingUp className="text-brand-danger rotate-180" size={24} />
          </div>
          <div className="text-xs text-sleep-400 mt-2 bg-sleep-900/50 rounded inline-block px-2 py-1">Estimated from acoustics</div>
        </BentoCard>

        {/* Timeline Chart Activity */}
        <BentoCard title="Event Timeline & Audio Energy" className="md:col-span-3 lg:col-span-4 row-span-2">
          <div className="h-full w-full pt-4">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={currentTimelineData} margin={{ top: 5, right: 0, left: -20, bottom: 0 }}>
                <XAxis dataKey="time" stroke="#545b99" fontSize={12} tickLine={false} axisLine={false} />
                <YAxis yAxisId="left" stroke="#545b99" fontSize={12} tickLine={false} axisLine={false} />
                <YAxis yAxisId="right" orientation="right" stroke="#7b83c2" fontSize={12} tickLine={false} axisLine={false} />
                <Tooltip
                  contentStyle={{ backgroundColor: 'rgba(16, 18, 35, 0.9)', border: '1px solid #3c4173', borderRadius: '8px', color: '#fff' }}
                />
                <Line yAxisId="left" type="monotone" dataKey="events" stroke="#f87171" strokeWidth={3} dot={{ r: 4, strokeWidth: 2 }} activeDot={{ r: 6 }} name="Apnea Events" />
                <Line yAxisId="right" type="monotone" dataKey="noise" stroke="#6ee7b7" strokeWidth={2} dot={false} strokeDasharray="5 5" name="Audio Energy (dB)" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </BentoCard>

      </div>
    </div>
  );
};
