"use client";

import { useMemo } from "react";
import { flexRender, getCoreRowModel, useReactTable, type ColumnDef } from "@tanstack/react-table";

export default function DataTable({ rows, maxHeight = "max-h-72" }: { rows: Record<string, unknown>[]; maxHeight?: string }) {
  const columns = useMemo<ColumnDef<Record<string, unknown>>[]>(() => {
    if (!rows.length) return [];
    return Object.keys(rows[0]).map((key) => ({
      accessorKey: key,
      header: key,
      cell: (info) => {
        const val = info.getValue();
        if (val === null || val === undefined) return <span className="italic text-zinc-400">null</span>;
        return String(val);
      },
    }));
  }, [rows]);

  const table = useReactTable({ data: rows, columns, getCoreRowModel: getCoreRowModel() });

  if (!rows.length) return null;

  return (
    <div className={`mt-3 overflow-auto rounded-2xl border border-claude-border/80 bg-white/80 backdrop-blur-sm ${maxHeight}`}>
      <table className="min-w-full divide-y divide-claude-border/70 text-xs">
        <thead className="sticky top-0 bg-[#f6f4ee]/95 backdrop-blur-sm">
          {table.getHeaderGroups().map((hg) => (
            <tr key={hg.id}>
              {hg.headers.map((header) => (
                <th key={header.id} className="whitespace-nowrap px-3.5 py-2.5 text-left font-medium text-claude-muted">
                  {flexRender(header.column.columnDef.header, header.getContext())}
                </th>
              ))}
            </tr>
          ))}
        </thead>
        <tbody className="divide-y divide-claude-border/50">
          {table.getRowModel().rows.map((row) => (
            <tr key={row.id} className="transition-colors hover:bg-[#faf8f3]">
              {row.getVisibleCells().map((cell) => (
                <td key={cell.id} className="whitespace-nowrap px-3.5 py-2 text-claude-ink/90">
                  {flexRender(cell.column.columnDef.cell, cell.getContext())}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
