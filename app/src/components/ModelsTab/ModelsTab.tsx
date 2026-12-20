import { useSearch } from '@tanstack/react-router';
import { ModelManagement } from '@/components/ServerSettings/ModelManagement';
import { isEngineCapabilityFilter } from '@/lib/utils/engineCapabilities';

export function ModelsTab() {
  const search = useSearch({ strict: false }) as { capability?: unknown };
  const capability = isEngineCapabilityFilter(search.capability) ? search.capability : undefined;
  return (
    <div className="h-full flex flex-col">
      <ModelManagement capability={capability} />
    </div>
  );
}
